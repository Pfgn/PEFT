# Copyright 2024-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
vbLoRA (Vector-Based LoRA) 层实现模块

本模块实现了 vbLoRA 的核心层类，包括：
1. VBLoRALayer - 基类，定义 vbLoRA adapter 层的基本接口
2. Linear - 在 nn.Linear 基础上实现的 vbLoRA 适配层

vbLoRA 的核心创新：
- 使用向量库（vector bank）存储一组可训练的向量，shape: (num_vectors, vector_length)
- 通过可训练的 logits 进行 Top-K 选择和 Softmax 加权
- 从向量库中动态组合出低秩矩阵 A 和 B

计算流程：
1. logits_A: (r, in_tile, num_vectors) -> Top-K -> Softmax -> 加权求和 -> A: (r, in_features)
2. logits_B: (out_tile, r, num_vectors) -> Top-K -> Softmax -> 加权求和 -> B: (out_features, r)
3. 权重更新: ΔW = B @ A

其中 in_tile = in_features / vector_length, out_tile = out_features / vector_length
"""

import warnings
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from peft.tuners.tuners_utils import BaseTunerLayer, check_adapters_to_merge
from peft.utils.other import transpose


class VBLoRALayer(BaseTunerLayer):
    """
    vbLoRA 适配器层基类
    
    继承自 BaseTunerLayer，提供 vbLoRA 层的通用接口。
    
    核心属性:
        adapter_layer_names: 可训练的 adapter 权重名称
            - vblora_logits_A: 用于组合矩阵 A 的 logits
            - vblora_logits_B: 用于组合矩阵 B 的 logits
            - vblora_vector_bank: 共享的向量库
        r: 每个 adapter 的秩值
        topk: 每个 adapter 的 Top-K 选择数
        vblora_logits_A: 可训练的 logits，shape: (r, in_tile, num_vectors)
        vblora_logits_B: 可训练的 logits，shape: (out_tile, r, num_vectors)
        vblora_vector_bank: 共享的向量库，shape: (num_vectors, vector_length)
    """
    
    # 可训练的 adapter 权重名称
    adapter_layer_names = ("vblora_logits_A", "vblora_logits_B", "vblora_vector_bank")

    def __init__(self, base_layer: nn.Module, **kwargs):
        """
        初始化 vbLoRA 层基类
        
        参数:
            base_layer: 要适配的原始层 (nn.Linear 或 Conv1D)
            **kwargs: 额外参数
        """
        self.base_layer = base_layer
        self.r = {}
        self.topk = {}
        self.vblora_dropout = nn.ModuleDict({})

        # 存储可训练的 logits
        self.vblora_logits_A = nn.ParameterDict({})
        self.vblora_logits_B = nn.ParameterDict({})

        # 标记权重是否已合并
        self._disable_adapters = False
        self.merged_adapters = []

        base_layer = self.get_base_layer()
        if isinstance(base_layer, nn.Linear):
            in_features, out_features = base_layer.in_features, base_layer.out_features
        elif isinstance(base_layer, Conv1D):
            in_features, out_features = (
                base_layer.weight.ds_shape if hasattr(base_layer.weight, "ds_shape") else base_layer.weight.shape
            )

        self.in_features = in_features
        self.out_features = out_features
        self.kwargs = kwargs

    @property
    def merged(self) -> bool:
        """检查 adapter 权重是否已合并到基础层"""
        return bool(self.merged_adapters)

    def update_layer(
        self,
        adapter_name: str,
        vblora_vector_bank,
        r: int,
        topk: int,
        num_vectors: int,
        vector_length: float,
        vblora_dropout: float = 0.0,
        init_logits_std: float = 0.01,
        inference_mode: bool = False,
        **kwargs,
    ):
        """
        更新 adapter 层参数
        
        为指定的 adapter 初始化 vbLoRA 层的参数。
        
        参数:
            adapter_name: adapter 名称
            vblora_vector_bank: 共享的向量库
            r: 秩值
            topk: Top-K 选择数
            num_vectors: 向量库中向量的数量
            vector_length: 每个向量的长度
            vblora_dropout: dropout 概率
            init_logits_std: logits 的初始化标准差
            inference_mode: 是否为推理模式
        """
        if r <= 0:
            raise ValueError(f"`r` {r} 应该是正整数")
        if topk <= 0:
            raise ValueError(f"`topk` {topk} 应该是正整数")

        # 检查输入/输出维度是否能被 vector_length 整除
        if self.in_features % vector_length != 0:
            raise ValueError(f"`in_features` {self.in_features} 必须能被 `vector_length` {vector_length} 整除")
        if self.out_features % vector_length != 0:
            raise ValueError(
                f"`out_features` {self.out_features} 必须能被 `vector_length` {vector_length} 整除"
            )

        self.r[adapter_name] = r
        self.topk[adapter_name] = topk
        if vblora_dropout > 0.0:
            vblora_dropout_layer = nn.Dropout(p=vblora_dropout)
        else:
            vblora_dropout_layer = nn.Identity()
        self.vblora_dropout.update(nn.ModuleDict({adapter_name: vblora_dropout_layer}))
        
        # 初始化 logits
        # logits_A: (r, in_tile, num_vectors)，用于组合矩阵 A
        self.vblora_logits_A[adapter_name] = nn.Parameter(
            torch.zeros(r, self.in_features // vector_length, num_vectors), requires_grad=True
        )
        # logits_B: (out_tile, r, num_vectors)，用于组合矩阵 B
        self.vblora_logits_B[adapter_name] = nn.Parameter(
            torch.zeros(self.out_features // vector_length, r, num_vectors), requires_grad=True
        )
        self.vblora_vector_bank = vblora_vector_bank
        self.reset_vblora_logits(adapter_name, init_logits_std)
        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(self.active_adapters, inference_mode=inference_mode)

    def reset_vblora_logits(self, adapter_name, init_logits_std):
        """
        重置 vbLoRA logits
        
        使用正态分布 N(0, init_logits_std) 初始化 logits。
        
        参数:
            adapter_name: adapter 名称
            init_logits_std: 初始化标准差
        """
        if adapter_name in self.vblora_logits_A.keys():
            with torch.no_grad():
                nn.init.normal_(self.vblora_logits_A[adapter_name], 0, init_logits_std)
                nn.init.normal_(self.vblora_logits_B[adapter_name], 0, init_logits_std)


class Linear(nn.Linear, VBLoRALayer):
    """
    vbLoRA 线性层实现
    
    继承自 nn.Linear 和 VBLoRALayer，将标准线性层转换为 vbLoRA 适配层。
    
    核心计算逻辑：
    1. 使用 logits_A 从向量库中组合出矩阵 A: (r, in_features)
    2. 使用 logits_B 从向量库中组合出矩阵 B: (out_features, r)
    3. 计算增量输出: h = Wx + B @ A @ x
    
    矩阵组合过程（以 A 为例）：
    - logits_A: (r, in_tile, num_vectors)
    - 对每个 (r, in_tile) 位置，选择 topk 个向量索引
    - 使用 Softmax 计算权重
    - 加权求和得到该位置的向量
    - 最终 reshape 为 (r, in_features)
    """
    
    def __init__(
        self,
        base_layer,
        vblora_vector_bank,
        adapter_name: str,
        r: int,
        num_vectors: int,
        vector_length: int,
        topk: int = 2,
        vblora_dropout: float = 0.0,
        init_logits_std: float = 0.01,
        fan_in_fan_out: bool = False,  # 如果目标层以 (fan_in, fan_out) 方式存储权重，设为 True
        is_target_conv_1d_layer: bool = False,
        **kwargs,
    ) -> None:
        """
        初始化 vbLoRA 线性层
        
        参数:
            base_layer: 原始线性层
            vblora_vector_bank: 共享的向量库
            adapter_name: adapter 名称
            r: 秩值
            num_vectors: 向量库中向量的数量
            vector_length: 每个向量的长度
            topk: Top-K 选择数
            vblora_dropout: dropout 概率
            init_logits_std: logits 的初始化标准差
            fan_in_fan_out: 是否需要转置权重
            is_target_conv_1d_layer: 目标层是否是 Conv1D
            **kwargs: 额外参数
        """
        # 从 nn.Linear 的父类视角获取初始化，即 nn.Module.__init__，这应该总是被调用
        super(nn.Linear, self).__init__()
        VBLoRALayer.__init__(self, base_layer, **kwargs)
        self.fan_in_fan_out = fan_in_fan_out
        self._active_adapter = adapter_name
        self.update_layer(
            adapter_name, vblora_vector_bank, r, topk, num_vectors, vector_length, vblora_dropout, init_logits_std
        )
        self.is_target_conv_1d_layer = is_target_conv_1d_layer

    def merge(self, safe_merge: bool = False, adapter_names: Optional[list[str]] = None) -> None:
        """
        将 adapter 权重合并到基础层权重中
        
        参数:
            safe_merge: 如果为 True，会在原始权重的副本上执行合并操作并检查 NaN。
                       这有助于检查合并操作是否会产生 NaN。默认为 False。
            adapter_names: 要合并的 adapter 名称列表。如果为 None，将合并所有活跃的 adapter。
        """
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            # 没有要合并的 adapter
            return

        for active_adapter in adapter_names:
            if active_adapter in self.vblora_logits_A.keys():
                base_layer = self.get_base_layer()
                if safe_merge:
                    # 注意 safe_merge 会比普通合并慢，因为有复制操作
                    orig_weights = base_layer.weight.data.clone()
                    orig_weights += self.get_delta_weight(active_adapter)
                    if not torch.isfinite(orig_weights).all():
                        raise ValueError(
                            f"合并的权重中检测到 NaN。adapter {active_adapter} 似乎已损坏"
                        )
                    base_layer.weight.data = orig_weights
                else:
                    base_layer.weight.data += self.get_delta_weight(active_adapter)
                self.merged_adapters.append(active_adapter)

    def unmerge(self) -> None:
        """
        从基础层权重中分离 adapter 权重
        """
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return

        while len(self.merged_adapters) > 0:
            active_adapter = self.merged_adapters.pop()
            if active_adapter in self.vblora_logits_A.keys():
                self.get_base_layer().weight.data -= self.get_delta_weight(active_adapter)

    def _get_low_rank_matrix(self, logits: torch.tensor, vblora_vector_bank, topk) -> torch.Tensor:
        """
        从向量库中组合出低秩矩阵
        
        核心逻辑：
        1. 对 logits 进行 Top-K 选择，得到 top_k_logits 和 indices
        2. 对 top_k_logits 应用 Softmax，得到权重
        3. 根据 indices 从向量库中取出对应的向量
        4. 加权求和得到最终的矩阵
        
        参数:
            logits: 可训练的 logits，shape: (..., num_vectors)
            vblora_vector_bank: 向量库，shape: (num_vectors, vector_length)
            topk: Top-K 选择的数量
            
        返回:
            组合出的矩阵，shape: (..., vector_length)
        """
        top_k_logits, indices = logits.topk(topk, dim=-1)
        topk_weights = F.softmax(top_k_logits, dim=-1)
        return (topk_weights.unsqueeze(-1) * vblora_vector_bank[indices]).sum(-2)

    def _get_lora_matrices(self, adapter, cast_to_fp32=False) -> tuple[torch.Tensor, torch.Tensor]:
        """
        获取 LoRA 矩阵 A 和 B
        
        从 logits 和向量库中动态组合出矩阵 A 和 B。
        
        参数:
            adapter: adapter 名称
            cast_to_fp32: 是否转换为 float32（用于 CPU 上的合并操作）
            
        返回:
            (A, B) 元组，其中 A: (r, in_features)，B: (out_features, r)
        """
        vblora_logits_A = self.vblora_logits_A[adapter]
        vblora_logits_B = self.vblora_logits_B[adapter]

        # 训练时检查是否有无穷值。如果发现，可能是从 `save_only_topk_weights` 模型恢复训练
        if self.training and vblora_logits_A[0, 0].isinf().any():
            raise RuntimeError(
                "在 VB-LoRA logits 中发现无穷值。确保不是从 `save_only_topk_weights` 模型恢复训练。"
            )

        vblora_vector_bank = self.vblora_vector_bank[adapter].to(vblora_logits_A.device)
        topk = self.topk[adapter]
        
        # 如果用户想要在 CPU 上合并 float16 的 adapter 权重，
        # 需要将权重转换为 float32，执行合并，然后转换回 float16，
        # 因为在 torch + cpu + fp16 环境下不支持 @ 和 matmul 操作
        if cast_to_fp32:
            vblora_logits_A = vblora_logits_A.float()
            vblora_logits_B = vblora_logits_B.float()
            vblora_vector_bank = vblora_vector_bank.float()

        # 组合矩阵 A: (rank, in_tile, vector_length) -> (rank, in_tile x vector_length) = (r, in_features)
        A = self._get_low_rank_matrix(vblora_logits_A, vblora_vector_bank, topk).reshape(vblora_logits_A.shape[0], -1)
        
        # 组合矩阵 B: (out_tile, rank, vector_length) -> (out_tile, vector_length, rank) -> (out_tile x vector_length, rank) = (out_features, r)
        B = (
            self._get_low_rank_matrix(vblora_logits_B, vblora_vector_bank, topk)
            .transpose(1, 2)
            .reshape(-1, vblora_logits_B.shape[1])
        )
        return A, B

    def get_delta_weight(self, adapter) -> torch.Tensor:
        """
        计算给定 adapter 的增量权重
        
        计算公式：ΔW = B @ A
        
        参数:
            adapter: adapter 名称
            
        返回:
            增量权重矩阵
        """
        device = self.vblora_logits_A[adapter].device
        dtype = self.vblora_logits_A[adapter].dtype
        cast_to_fp32 = device.type == "cpu" and dtype == torch.float16
        A, B = self._get_lora_matrices(adapter, cast_to_fp32)
        output_tensor = transpose(B @ A, self.fan_in_fan_out)
        return output_tensor

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """
        前向传播
        
        计算过程：
        1. 先计算基础层的输出: h = Wx
        2. 从向量库中组合出矩阵 A 和 B
        3. 计算 vbLoRA 增量: Δh = B @ A @ x
        4. 最终输出: h = Wx + Δh
        
        参数:
            x: 输入张量
            *args: 额外位置参数
            **kwargs: 额外关键字参数
            
        返回:
            输出张量
        """
        previous_dtype = x.dtype
        if self.disable_adapters:
            # 如果禁用 adapter，先取消合并（如果已合并），然后使用基础层
            if self.merged:
                self.unmerge()
            result = self.base_layer(x, *args, **kwargs)
        elif self.merged:
            # 如果已合并，直接使用基础层（权重已包含 adapter）
            result = self.base_layer(x, *args, **kwargs)
        else:
            # 正常情况：计算基础层输出 + adapter 增量
            result = self.base_layer(x, *args, **kwargs)
            for active_adapter in self.active_adapters:
                if active_adapter not in self.vblora_logits_A.keys():
                    continue
                A, B = self._get_lora_matrices(active_adapter)
                x = x.to(self.vblora_vector_bank[active_adapter].dtype)
                dropout = self.vblora_dropout[active_adapter]
                result = result + F.linear(F.linear(dropout(x), A), B)
        result = result.to(previous_dtype)
        return result
