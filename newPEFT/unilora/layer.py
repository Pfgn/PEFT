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
UniLoRA 层实现模块

本模块实现了UniLoRA的核心层类，包括：
1. UniLoRALayer - 基类，定义了UniLoRA adapter层的基本接口和参数管理
2. Linear - 在nn.Linear基础上实现的UniLoRA适配层

UniLoRA的核心创新在于：
- 不直接学习完整的LoRA矩阵A和B，而是通过共享的向量库(theta_d)和索引来重构这些矩阵
- 使用稀疏等距投影矩阵实现全局参数共享
- 只需要训练一个紧凑的向量即可适配整个模型

工作原理：
1. 初始化一个向量库 theta_d (长度为theta_d_length)
2. 为每一层的A矩阵和B矩阵生成随机索引，指向向量库中的特定位置
3. 训练过程中只更新向量库中的参数
4. 推理时，通过索引从向量库中取出对应向量并缩放，得到完整的A和B矩阵
"""

import warnings
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from peft.tuners.tuners_utils import BaseTunerLayer, check_adapters_to_merge
from peft.utils.other import transpose
from .._buffer_dict import BufferDict


class UniLoRALayer(BaseTunerLayer):
    """
    UniLoRA适配器层基类
    
    继承自BaseTunerLayer，提供了UniLoRA层的通用接口。
    负责管理：
    - 共享的向量库参数(unilora_theta_d)
    - 索引映射(unilora_indices_A, unilora_indices_B)
    - 缩放因子(unilora_scales_A, unilora_scales_B)
    - Dropout层
    
    属性说明:
        adapter_layer_names: 可以包含adapter权重的层名称列表
        base_layer: 原始的基底层(nn.Linear或Conv1D)
        r: 每个adapter的秩(rank)值
        unilora_dropout: Dropout层字典
        unilora_indices_A: A矩阵的索引字典，指向向量库
        unilora_indices_B: B矩阵的索引字典，指向向量库
        unilora_scales_A: A矩阵的缩放因子
        unilora_scales_B: B矩阵的缩放因子
        unilora_theta_d: 共享的可训练向量库参数
    """

    adapter_layer_names = ("unilora_theta_d",)

    def __init__(self, base_layer: nn.Module, **kwargs):
        """
        初始化UniLoRA层基类
        
        参数:
            base_layer: 要适配的原始层(nn.Linear或Conv1D)
            **kwargs: 额外参数
        """
        self.base_layer = base_layer
        self.r = {}
        self.unilora_dropout = nn.ModuleDict({})

        # 存储索引的BufferDict，用于指向向量库中的位置
        self.unilora_indices_A = BufferDict({}, persistent=True)
        self.unilora_indices_B = BufferDict({}, persistent=True)
        
        # 存储缩放因子的BufferDict，用于归一化
        self.unilora_scales_A = BufferDict({}, persistent=True)
        self.unilora_scales_B = BufferDict({}, persistent=True)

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
        """检查adapter权重是否已合并到基础层"""
        return bool(self.merged_adapters)

    def update_layer(
        self,
        adapter_name: str,
        unilora_theta_d,
        r: int,
        theta_d_length: int,
        unilora_dropout: float = 0.0,
    ):
        """
        更新adapter层参数
        
        为指定的adapter初始化UniLoRA层的参数，包括：
        - 秩值r
        - Dropout层
        - 共享的向量库引用
        - 随机初始化的索引
        
        参数:
            adapter_name: adapter名称
            unilora_theta_d: 共享的向量库参数
            r: 秩值
            theta_d_length: 向量库长度
            unilora_dropout: dropout概率
        """
        if r <= 0:
            raise ValueError(f"`r` {r} should be a positive integer value")
        
        self.r[adapter_name] = r
        
        if unilora_dropout > 0.0:
            unilora_dropout_layer = nn.Dropout(p=unilora_dropout)
        else:
            unilora_dropout_layer = nn.Identity()
        self.unilora_dropout.update(nn.ModuleDict({adapter_name: unilora_dropout_layer}))

        # 存储对共享向量库的引用
        self.unilora_theta_d = unilora_theta_d
        
        # 初始化索引并移动到正确设备
        self.reset_unilora_parameters(adapter_name, theta_d_length)
        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(self.active_adapters)

    def reset_unilora_parameters(self, adapter_name, theta_d_length):
        """
        随机初始化索引参数
        
        为A矩阵和B矩阵生成随机索引，这些索引指向共享向量库中的位置。
        索引的初始化是UniLoRA实现参数共享的关键机制。
        
        参数:
            adapter_name: adapter名称
            theta_d_length: 向量库长度
        """
        if adapter_name in self.unilora_theta_d.keys():
            # 生成随机索引，指向向量库中的位置
            # A矩阵索引: shape (r, in_features) - 每列对应一个A矩阵列
            indices_A = torch.randint(0, theta_d_length, (self.r[adapter_name], self.in_features), dtype=torch.long)
            # B矩阵索引: shape (out_features, r) - 每行对应一个B矩阵行
            indices_B = torch.randint(0, theta_d_length, (self.out_features, self.r[adapter_name]), dtype=torch.long) 
            
            self.unilora_indices_A[adapter_name] = indices_A
            self.unilora_indices_B[adapter_name] = indices_B
              
    def update_norm(
        self,
        adapter_name: str,
        unilora_scales_A,
        unilora_scales_B,
    ):   
        """
        更新缩放因子（归一化系数）
        
        根据每个索引在全局范围内被使用的次数计算归一化因子，
        确保不同索引的使用不会因为频率差异导致数值不稳定。
        
        参数:
            adapter_name: adapter名称
            unilora_scales_A: A矩阵的缩放因子
            unilora_scales_B: B矩阵的缩放因子
        """
        if adapter_name in self.unilora_theta_d.keys():
            base_layer = self.get_base_layer()
            target_device = base_layer.weight.device
            target_dtype = base_layer.weight.dtype

            self.unilora_scales_A[adapter_name] = unilora_scales_A.to(
                device=target_device, dtype=target_dtype
            )
            self.unilora_scales_B[adapter_name] = unilora_scales_B.to(
                device=target_device, dtype=target_dtype
            )


class Linear(nn.Linear, UniLoRALayer):
    """
    UniLoRA线性层实现
    
    继承自nn.Linear和UniLoRALayer，将标准线性层转换为UniLoRA适配层。
    在前向传播时，通过索引从共享向量库中重构LoRA矩阵A和B，
    并计算增量输出: h = Wx + BAx
    
    核心思想：
    - 不直接存储和训练完整的A、B矩阵
    - 通过索引从共享向量库中"查表"获取A、B的各个元素
    - 使用缩放因子对查表结果进行归一化
    
    这种设计实现了：
    1. 极低的参数量 - 只需要一个向量库 + 索引 + 缩放因子
    2. 全局参数共享 - 同一向量可被多个层复用
    3. 稀疏投影 - 索引矩阵是稀疏的（每行只有一个非零元素）
    """
    
    def __init__(
        self,
        base_layer,
        unilora_theta_d,
        adapter_name: str,
        r: int,
        theta_d_length: int,
        unilora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,
        is_target_conv_1d_layer: bool = False,
        **kwargs,
    ) -> None:
        """
        初始化UniLoRA线性层
        
        参数:
            base_layer: 原始的线性层
            unilora_theta_d: 共享的向量库
            adapter_name: adapter名称
            r: 秩值
            theta_d_length: 向量库长度
            unilora_dropout: dropout概率
            fan_in_fan_out: 是否需要转置权重(gpt-2的Conv1D需要)
            is_target_conv_1d_layer: 目标层是否是Conv1D
            **kwargs: 额外参数
        """
        super(nn.Linear, self).__init__()
        UniLoRALayer.__init__(self, base_layer, **kwargs)
        self.fan_in_fan_out = fan_in_fan_out
        self._active_adapter = adapter_name
        self.update_layer(
            adapter_name, unilora_theta_d, r, theta_d_length, unilora_dropout,
        )
        self.is_target_conv_1d_layer = is_target_conv_1d_layer

    def merge(self, safe_merge: bool = False, adapter_names: Optional[List[str]] = None) -> None:
        """
        合并adapter权重到基础层
        
        将UniLoRA的增量权重合并到基础层的权重中，
        合并后可以直接使用基础层进行推理，无需额外的adapter计算。
        
        参数:
            safe_merge: 是否进行安全检查（检查NaN）
            adapter_names: 要合并的adapter列表
        """
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            return

        for active_adapter in adapter_names:
            if active_adapter in self.unilora_indices_A.keys():
                base_layer = self.get_base_layer()
                if safe_merge:
                    orig_weights = base_layer.weight.data.clone()
                    orig_weights += self.get_delta_weight(active_adapter)
                    if not torch.isfinite(orig_weights).all():
                        raise ValueError(
                            f"NaNs detected in the merged weights. The adapter {active_adapter} seems to be broken"
                        )
                    base_layer.weight.data = orig_weights
                else:
                    base_layer.weight.data += self.get_delta_weight(active_adapter)
                self.merged_adapters.append(active_adapter)

    def unmerge(self) -> None:
        """
        从基础层中分离adapter权重
        
        将合并的权重从基础层中分离出来，恢复到原始状态。
        """
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return

        while len(self.merged_adapters) > 0:
            active_adapter = self.merged_adapters.pop()
            if active_adapter in self.unilora_indices_A.keys():
                self.get_base_layer().weight.data -= self.get_delta_weight(active_adapter)

    def _get_lora_matrices(self, adapter, cast_to_fp32=False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从向量库中重构LoRA矩阵A和B
        
        这是UniLoRA的核心逻辑：
        1. 使用索引从向量库中取出对应的向量
        2. 应用缩放因子进行归一化
        3. 重构出完整的A和B矩阵
        
        参数:
            adapter: adapter名称
            cast_to_fp32: 是否转换为FP32进行计算(提高精度)
            
        返回:
            A, B: 重构后的LoRA矩阵
        """
        unilora_indices_A = self.unilora_indices_A[adapter] 
        unilora_indices_B = self.unilora_indices_B[adapter] 

        # 检查 NaN 或 Inf (虽然对于 LongTensor 索引不太可能，但保留作为最佳实践)
        # 注意：这里我们检查的是 weights 是否被正确初始化/加载，而不是索引本身的值
        
        unilora_theta_d = self.unilora_theta_d[adapter].to(unilora_indices_A.device)
        
        if cast_to_fp32:
            # 索引不需要 cast to float，只有计算结果需要
            unilora_theta_d = unilora_theta_d.float()

        # 核心逻辑：使用索引从向量库中取出向量，然后乘以缩放因子
        # A矩阵 = Bank[indices_A] * scale_A
        A = unilora_theta_d[unilora_indices_A.long()] * self.unilora_scales_A[adapter]
        B = unilora_theta_d[unilora_indices_B.long()] * self.unilora_scales_B[adapter]
        
        # Cast back if necessary (handled implicitly by torch usually, but good to be explicit if needed)
        if cast_to_fp32:
             A = A.float()
             B = B.float()

        return A, B

    def get_delta_weight(self, adapter) -> torch.Tensor:
        """
        计算adapter的增量权重
        
        计算BA的结果，其中B和A是从向量库中重构出来的。
        
        参数:
            adapter: adapter名称
            
        返回:
            增量权重矩阵 ΔW = BA^T
        """
        device = self.unilora_indices_A[adapter].device
        # Note: indices are Long, we usually want the dtype of the output (which depends on theta_d/scales)
        # Using theta_d's dtype is safer for checking fp16/32 mismatch
        dtype = self.unilora_theta_d[adapter].dtype 
        
        cast_to_fp32 = device.type == "cpu" and dtype == torch.float16
        
        A, B = self._get_lora_matrices(adapter, cast_to_fp32)
        
        # 计算 B @ A
        output_tensor = transpose(B @ A, self.fan_in_fan_out)
        return output_tensor

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """
        前向传播
        
        实现了UniLoRA的推理逻辑：
        1. 如果adapter被禁用，只使用基础层输出
        2. 如果adapter已合并到基础层，只使用基础层输出
        3. 否则，计算基础层输出 + UniLoRA增量输出
        
        输出 = Wx + (BA)x = Wx + B(Ax)
        
        参数:
            x: 输入张量
            *args, **kwargs: 传递给基础层的额外参数
            
        返回:
            输出张量
        """
        previous_dtype = x.dtype
        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self.base_layer(x, *args, **kwargs)
        elif self.merged:
            result = self.base_layer(x, *args, **kwargs)
        else:
            result = self.base_layer(x, *args, **kwargs)
            for active_adapter in self.active_adapters:
                if active_adapter not in self.unilora_indices_A.keys():
                    continue
                
                A, B = self._get_lora_matrices(active_adapter)
                
                x = x.to(self.unilora_theta_d[active_adapter].dtype)
                dropout = self.unilora_dropout[active_adapter]
                
                # 标准LoRA计算: x @ A @ B
                result = result + F.linear(F.linear(dropout(x), A), B)
        
        result = result.to(previous_dtype)
        return result