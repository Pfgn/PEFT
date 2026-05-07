# Copyright 2023-present the HuggingFace Inc. team.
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
VeRA (Vector-based Random Matrix Adaptation) 层实现模块

本模块实现了 VeRA 的核心层类，包括：
1. VeraLayer - 基类，定义 VeRA adapter 层的基本接口
2. Linear - 在 nn.Linear 基础上实现的 VeRA 适配层

VeRA 的核心创新：
- 使用固定的随机矩阵 A (r × in_features) 和 B (out_features × r)
- 只训练两个缩放向量：
  - lambda_d: 对 A 矩阵的行进行缩放，shape (r,)
  - lambda_b: 对 B 矩阵的列进行缩放，shape (out_features,)
- 权重更新公式：ΔW = B @ diag(lambda_b) @ diag(lambda_d) @ A

与 LoRA 对比：
- LoRA: ΔW = B @ A，训练 A 和 B 的所有参数
- VeRA: ΔW = (lambda_b * B) @ (lambda_d * A)，A 和 B 固定，只训练 lambda

优势：
- 参数量极少：只需训练 (r + out_features) 个参数
- 可以使用更大的秩 r，因为 A 和 B 不占用可训练参数量
"""

import warnings
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from peft.tuners.tuners_utils import BaseTunerLayer, check_adapters_to_merge
from peft.utils.other import transpose

from .._buffer_dict import BufferDict


class VeraLayer(BaseTunerLayer):
    """
    VeRA 适配器层基类
    
    继承自 BaseTunerLayer，提供 VeRA 层的通用接口。
    
    核心属性:
        adapter_layer_names: 可训练的 adapter 权重名称 (lambda_b, lambda_d)
        other_param_names: 非训练的投影矩阵名称 (vera_A, vera_B)
        vera_lambda_b: 可训练的缩放向量，用于缩放 B 矩阵的列
        vera_lambda_d: 可训练的缩放向量，用于缩放 A 矩阵的行
        vera_A: 固定的随机投影矩阵 A (共享)
        vera_B: 固定的随机投影矩阵 B (共享)
        
    说明:
        vera_A 和 vera_B 是 BufferDict，不是 ParameterDict，
        意味着它们不会被优化器更新，只作为固定的投影矩阵使用。
    """
    
    # 可训练的 adapter 权重名称
    adapter_layer_names = ("vera_lambda_b", "vera_lambda_d")
    # 非训练的投影矩阵名称
    other_param_names = ("vera_A", "vera_B")

    def __init__(self, base_layer: nn.Module, **kwargs):
        """
        初始化 VeRA 层基类
        
        参数:
            base_layer: 要适配的原始层 (nn.Linear 或 Conv1D)
            **kwargs: 额外参数
        """
        self.base_layer = base_layer
        self.r = {}
        self.vera_dropout = nn.ModuleDict({})

        # 存储可训练的缩放向量
        self.vera_lambda_b = nn.ParameterDict({})
        self.vera_lambda_d = nn.ParameterDict({})

        # 存储对 vera_A/B BufferDict 的引用
        # 如果为 None，则避免使用随机权重进行计算
        self.vera_A: Optional[BufferDict] = None
        self.vera_B: Optional[BufferDict] = None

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
        adapter_name,
        vera_A: BufferDict,
        vera_B: BufferDict,
        r,
        vera_dropout,
        init_weights,
        d_initial: float = 0.1,
        inference_mode: bool = False,
        **kwargs,
    ):
        """
        更新 adapter 层参数
        
        为指定的 adapter 初始化 VeRA 层的参数，包括：
        - 秩值 r
        - Dropout 层
        - 可训练的缩放向量 lambda_b 和 lambda_d
        - 对共享投影矩阵的引用
        
        参数:
            adapter_name: adapter 名称
            vera_A: 共享的随机投影矩阵 A
            vera_B: 共享的随机投影矩阵 B
            r: 秩值
            vera_dropout: dropout 概率
            init_weights: 是否初始化权重
            d_initial: lambda_d 的初始值
            inference_mode: 是否为推理模式
        """
        if r <= 0:
            raise ValueError(f"`r` 应该是正整数，但传入的值是 {r}")
        self.r[adapter_name] = r
        if vera_dropout > 0.0:
            vera_dropout_layer = nn.Dropout(p=vera_dropout)
        else:
            vera_dropout_layer = nn.Identity()

        self.vera_dropout.update(nn.ModuleDict({adapter_name: vera_dropout_layer}))
        
        # 实际的可训练参数：两个缩放向量
        # lambda_b: 对 B 矩阵的列进行缩放，初始化为全 1
        self.vera_lambda_b[adapter_name] = nn.Parameter(torch.ones(self.out_features), requires_grad=True)
        # lambda_d: 对 A 矩阵的行进行缩放，初始化为随机值
        self.vera_lambda_d[adapter_name] = nn.Parameter(torch.randn(r), requires_grad=True)

        # 对 vera_A/B buffers 的非训练引用
        self.vera_A = vera_A
        self.vera_B = vera_B
        
        if adapter_name not in vera_A:
            # 这意味着这不是第一个 VeRA adapter，需要为这个 adapter 添加条目
            if len(self.vera_A) < 1:
                raise ValueError(
                    "`vera_A` 和 `vera_B` buffers 为空。这不应该发生。请报告此问题。"
                )
            # 可以取任何现有 adapter 的参数，因为它们应该都是相同的
            vera_A_param = list(self.vera_A.values())[0]
            vera_B_param = list(self.vera_B.values())[0]

            error_tmpl = (
                "{} 的大小为 {} 但需要 {} 或更大；这可能是因为在第一个 VeRA adapter 之后"
                "添加了不兼容形状的额外 VeRA adapter。"
            )
            # 检查输入大小
            if vera_A_param.shape[1] < self.in_features:
                raise ValueError(error_tmpl.format("vera_A", vera_A_param.shape[1], self.in_features))
            # 检查输出大小
            if vera_B_param.shape[0] < self.out_features:
                raise ValueError(error_tmpl.format("vera_B", vera_B_param.shape[0], self.out_features))
            # 检查 r
            error_tmpl = (
                "{} 的大小为 {} 但需要 {} 或更大；这可能是因为在第一个 VeRA adapter 之后"
                "添加了秩更低的额外 VeRA adapter；反向加载 adapter 可能解决此问题。"
            )
            if vera_A_param.shape[0] < self.r[adapter_name]:
                raise ValueError(error_tmpl.format("vera_A", vera_A_param.shape[0], self.r[adapter_name]))
            if vera_B_param.shape[1] < self.r[adapter_name]:
                raise ValueError(error_tmpl.format("vera_B", vera_B_param.shape[1], self.r[adapter_name]))

            self.vera_A[adapter_name] = vera_A_param
            self.vera_B[adapter_name] = vera_B_param

        if init_weights:
            self.reset_vera_parameters(adapter_name, d_initial=d_initial)

        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(self.active_adapters, inference_mode=inference_mode)

    def reset_vera_parameters(self, adapter_name, d_initial: float = 0.1):
        """
        重置 VeRA 参数
        
        将 lambda_d 初始化为 d_initial，lambda_b 初始化为 0。
        
        参数:
            adapter_name: adapter 名称
            d_initial: lambda_d 的初始值
        """
        if adapter_name in self.vera_lambda_d.keys():
            with torch.no_grad():
                nn.init.zeros_(self.vera_lambda_d[adapter_name]).fill_(d_initial)
                nn.init.zeros_(self.vera_lambda_b[adapter_name])


class Linear(nn.Linear, VeraLayer):
    """
    VeRA 线性层实现
    
    继承自 nn.Linear 和 VeraLayer，将标准线性层转换为 VeRA 适配层。
    
    核心计算逻辑：
    1. 从共享的 vera_A 和 vera_B 中切片出适合当前层尺寸的子矩阵
    2. 使用 lambda_d 和 lambda_b 对子矩阵进行缩放
    3. 计算增量输出: h = Wx + lambda_b * B @ (lambda_d * A @ x)
    
    注意：
    - vera_A 和 vera_B 是全局共享的，所有层使用同一对随机矩阵
    - 每个层只需要切片出适合自己输入/输出维度的部分
    - 只训练 lambda_d 和 lambda_b 两个缩放向量
    """
    
    def __init__(
        self,
        base_layer,
        vera_A: BufferDict,
        vera_B: BufferDict,
        adapter_name: str,
        r: int = 0,
        vera_dropout: float = 0.0,
        fan_in_fan_out: bool = False,  # 如果目标层以 (fan_in, fan_out) 方式存储权重，设为 True
        is_target_conv_1d_layer: bool = False,
        init_weights: bool = True,
        d_initial: float = 0.1,
        **kwargs,
    ) -> None:
        """
        初始化 VeRA 线性层
        
        参数:
            base_layer: 原始线性层
            vera_A: 共享的随机投影矩阵 A
            vera_B: 共享的随机投影矩阵 B
            adapter_name: adapter 名称
            r: 秩值
            vera_dropout: dropout 概率
            fan_in_fan_out: 是否需要转置权重
            is_target_conv_1d_layer: 目标层是否是 Conv1D
            init_weights: 是否初始化权重
            d_initial: lambda_d 的初始值
            **kwargs: 额外参数
        """
        # 从 nn.Linear 的父类视角获取初始化，即 nn.Module.__init__，这应该总是被调用
        super(nn.Linear, self).__init__()
        VeraLayer.__init__(self, base_layer, **kwargs)
        self.fan_in_fan_out = fan_in_fan_out

        self._active_adapter = adapter_name
        self.update_layer(adapter_name, vera_A, vera_B, r, vera_dropout, init_weights, d_initial=d_initial)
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
            if active_adapter in self.vera_lambda_d.keys():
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
            if active_adapter in self.vera_lambda_d.keys():
                self.get_base_layer().weight.data -= self.get_delta_weight(active_adapter)

    def get_delta_weight(self, adapter) -> torch.Tensor:
        """
        计算给定 adapter 的增量权重
        
        计算公式：ΔW = (lambda_b * B) @ (lambda_d * A)
        
        参数:
            adapter: adapter 名称
            
        返回:
            增量权重矩阵
        """
        vera_A = self.vera_A[adapter]
        vera_B = self.vera_B[adapter]

        device = vera_B.device
        dtype = vera_B.dtype

        # 如果用户想要在 CPU 上合并 (b)float16 的 adapter 权重，
        # 需要将权重转换为 float32，执行合并，然后转换回 (b)float16，
        # 因为某些 CPU 的 bf16/fp16 矩阵乘法较慢
        cast_to_fp32 = device.type == "cpu" and (dtype == torch.float16 or dtype == torch.bfloat16)

        lambda_d = self.vera_lambda_d[adapter]
        lambda_b = self.vera_lambda_b[adapter]

        if cast_to_fp32:
            vera_A = vera_A.float()
            vera_B = vera_B.float()
            lambda_d = lambda_d.float()
            lambda_b = lambda_b.float()

        # 从共享的 vera_A 和 vera_B 中切片出适合当前层尺寸的子矩阵
        # vera_A 的形状是 (max_r, max_in_features)
        # vera_B 的形状是 (max_out_features, max_r)
        sliced_A = vera_A[:, : self.in_features].to(lambda_d.device)
        sliced_B = vera_B[: self.out_features, :].to(lambda_d.device)
        
        # 将 lambda 向量扩展为列向量，以便进行广播乘法
        lambda_b = lambda_b.unsqueeze(-1)
        lambda_d = lambda_d.unsqueeze(-1)
        
        # 计算增量权重: ΔW = (lambda_b * B) @ (lambda_d * A)
        output_tensor = transpose((lambda_b * sliced_B) @ (lambda_d * sliced_A), self.fan_in_fan_out)

        if cast_to_fp32:
            output_tensor = output_tensor.to(dtype=dtype)

        return output_tensor

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """
        前向传播
        
        计算过程：
        1. 先计算基础层的输出: h = Wx
        2. 计算 VeRA 增量: Δh = lambda_b * B @ (lambda_d * A @ x)
        3. 最终输出: h = Wx + Δh
        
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
                if active_adapter not in self.vera_lambda_d.keys():
                    continue

                lambda_d = self.vera_lambda_d[active_adapter]
                lambda_b = self.vera_lambda_b[active_adapter]

                vera_A = self.vera_A[active_adapter]
                vera_B = self.vera_B[active_adapter]

                # 由于被适配的层可能有不同的形状，而 VeRA 包含一对共享的 A 和 B 矩阵，
                # 我们将这些矩阵初始化为每个维度所需的最大尺寸。
                # 在前向传播期间，从共享的 vera_A 和 vera_B 中切片出所需的子矩阵。
                sliced_A = vera_A[:, : self.in_features].to(x.device)
                sliced_B = vera_B[: self.out_features, :].to(x.device)

                dropout = self.vera_dropout[active_adapter]
                x = x.to(lambda_d.dtype)
                
                # 计算 VeRA 增量：lambda_b * B @ (lambda_d * A @ x)
                # 分解步骤：
                # 1. dropout(x): 对输入应用 dropout
                # 2. F.linear(dropout(x), sliced_A): A @ x
                # 3. lambda_d * ...: 对 A 的行进行缩放
                # 4. F.linear(..., sliced_B): B @ (lambda_d * A @ x)
                # 5. lambda_b * ...: 对 B 的列进行缩放
                result = result + lambda_b * F.linear(lambda_d * F.linear(dropout(x), sliced_A), sliced_B)

        result = result.to(previous_dtype)
        return result

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "vera." + rep
