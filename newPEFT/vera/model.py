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
VeRA (Vector-based Random Matrix Adaptation) 模型模块

本模块实现了 VeRA 模型的核心逻辑，包括：
1. _kaiming_init - 使用 Kaiming 初始化生成随机投影矩阵
2. VeraModel - VeRA 模型类，负责将 VeRA 适配器注入到预训练模型中

VeRA 模型的特点：
- 使用一对全局共享的随机投影矩阵 A 和 B
- 所有适配层共享同一对 A 和 B 矩阵
- 每个适配层只训练自己的缩放向量 lambda_d 和 lambda_b
- 通过切片机制适配不同尺寸的层
"""

from __future__ import annotations

import math
import warnings
from typing import Union

import torch
import torch.nn as nn
from torch.nn.init import _calculate_correct_fan
from transformers.pytorch_utils import Conv1D

from peft.import_utils import is_bnb_4bit_available, is_bnb_available
from peft.tuners.tuners_utils import BaseTuner, BaseTunerLayer
from peft.utils import (
    TRANSFORMERS_MODELS_TO_VERA_TARGET_MODULES_MAPPING,
)

from .._buffer_dict import BufferDict
from ..tuners_utils import _maybe_include_all_linear_layers
from .config import VeraConfig
from .layer import Linear, VeraLayer


def _kaiming_init(
    tensor_or_shape: Union[torch.Tensor, tuple[int, ...]],
    generator: torch.Generator,
) -> torch.Tensor:
    """
    Kaiming 均匀初始化，适配使用 torch.Generator 进行 PRNG
    
    使用 Kaiming 初始化策略生成随机矩阵，确保矩阵元素服从均匀分布，
    适合作为神经网络的权重初始化。
    
    参数:
        tensor_or_shape: 要初始化的张量，或新张量的形状
        generator: 管理 PRNG 算法状态的生成器对象
        
    返回:
        初始化后的张量
    """
    if isinstance(tensor_or_shape, tuple):
        tensor = torch.empty(tensor_or_shape)
    else:
        tensor = tensor_or_shape
    fan = _calculate_correct_fan(tensor, "fan_in")
    gain = math.sqrt(2)
    std = gain / math.sqrt(fan)
    bound = math.sqrt(3.0) * std

    with torch.no_grad():
        return tensor.uniform_(-bound, bound, generator=generator)


class VeraModel(BaseTuner):
    """
    VeRA 模型类
    
    从预训练的 transformers 模型创建 VeRA 适配模型。
    
    核心职责：
    1. 初始化全局共享的随机投影矩阵 A 和 B
    2. 遍历模型，找到目标模块
    3. 将目标模块替换为 VeRA 适配层
    4. 管理所有适配层的缩放向量
    
    参数:
        model: 要适配的预训练模型
        config: VeRA 配置对象
        adapter_name: adapter 名称，默认为 "default"
        low_cpu_mem_usage: 是否在 meta 设备上创建空的 adapter 权重，用于加速加载
        
    返回:
        带有 VeRA 适配器的模型
        
    示例:
        >>> from transformers import AutoModelForCausalLM
        >>> from peft import VeraConfig, get_peft_model
        
        >>> base_model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m")
        >>> config = VeraConfig(r=128)
        >>> model = get_peft_model(base_model, config)
    
    属性:
        - model: 要适配的基础模型
        - peft_config: VeRA 配置对象
        - vera_A: 共享的随机投影矩阵 A (r × max_in_features)
        - vera_B: 共享的随机投影矩阵 B (max_out_features × r)
    """

    prefix: str = "vera_lambda_"
    tuner_layer_cls = VeraLayer
    target_module_mapping = TRANSFORMERS_MODELS_TO_VERA_TARGET_MODULES_MAPPING

    def _find_dim(self, config) -> tuple[int, int]:
        """
        查找所有 VeRA 适配层中最大的输入和输出维度
        
        遍历模型中的所有目标模块，找出最大的输入特征数 (in_features) 和
        输出特征数 (out_features)，用于确定共享的 vera_A 和 vera_B 矩阵的尺寸。
        
        参数:
            config: VeRA 配置对象
            
        返回:
            (最大输出维度, 最大输入维度) 的元组
        """
        model_config = self.get_model_config(self.model)

        peft_config = self._prepare_adapter_config(config, model_config)
        peft_config = _maybe_include_all_linear_layers(peft_config, self.model)

        largest_shape = None
        for key, module in self.model.named_modules():
            if not self._check_target_module_exists(peft_config, key):
                continue

            if isinstance(module, nn.Linear):
                module_shape = module.out_features, module.in_features
            elif isinstance(module, Conv1D):
                module_shape = module.weight.ds_shape if hasattr(module.weight, "ds_shape") else module.weight.shape
                module_shape = module_shape[::-1]
            else:
                continue

            if largest_shape is None:
                largest_shape = module_shape
                continue

            if module_shape != largest_shape:
                largest_shape = tuple(max(a, b) for a, b in zip(largest_shape, module_shape))

        if largest_shape is None:
            msg = "未找到与 VeRA 兼容的层类型。请检查 `peft_config.target_modules`。"
            raise ValueError(msg)

        return largest_shape

    def _init_vera_A_vera_B(self, config: VeraConfig, adapter_name: str) -> None:
        """
        初始化共享的随机投影矩阵 A 和 B
        
        使用 Kaiming 初始化生成随机矩阵，所有适配层共享同一对矩阵。
        矩阵尺寸由模型中最大的输入/输出维度决定。
        
        参数:
            config: VeRA 配置对象
            adapter_name: adapter 名称
        """
        linear_out_dim, linear_in_dim = self._find_dim(config)

        # 使用 persistent 参数来控制是否将 vera_A 和 vera_B 保存到 state dict
        self.vera_A = BufferDict({}, persistent=config.save_projection)
        self.vera_B = BufferDict({}, persistent=config.save_projection)

        # 如果知道种子，进行确定性初始化
        generator = torch.Generator(device="cpu").manual_seed(config.projection_prng_key)
        vera_A = _kaiming_init((config.r, linear_in_dim), generator=generator)
        vera_B = _kaiming_init((linear_out_dim, config.r), generator=generator)

        self.vera_A[adapter_name] = vera_A
        self.vera_B[adapter_name] = vera_B

    def _pre_injection_hook(self, model: nn.Module, config: VeraConfig, adapter_name: str) -> None:
        """
        在注入 adapter 之前的钩子函数
        
        在替换模块之前初始化 vera_A 和 vera_B 矩阵。
        """
        self._init_vera_A_vera_B(config, adapter_name)

    def _check_new_adapter_config(self, config: VeraConfig) -> None:
        """
        检查新 adapter 的配置
        
        确保新 adapter 的配置与现有 adapter 兼容。
        所有 adapter 必须使用相同的 projection_prng_key 和 save_projection 设置。
        
        参数:
            config: 新 adapter 的配置
            
        抛出:
            ValueError: 如果配置不兼容
        """
        super()._check_new_adapter_config(config)

        for existing_config in self.peft_config.values():
            if existing_config is config:
                # 跳过当前配置
                continue

            if existing_config.projection_prng_key != config.projection_prng_key:
                raise ValueError(
                    f"VeRA PRNG 初始化密钥对所有 adapter 必须相同。"
                    f"得到 {config.projection_prng_key=}，但之前的配置有 {existing_config.projection_prng_key}。"
                )

        save_project_unique_values = sorted({config.save_projection for config in self.peft_config.values()})
        if len(save_project_unique_values) > 1:
            raise ValueError(
                "VeRA 投影权重必须对所有 adapter 都保存或都不保存，但得到多个不同的值: "
                f"{save_project_unique_values}"
            )

    def _create_and_replace(
        self,
        vera_config,
        adapter_name,
        target,
        target_name,
        parent,
        current_key,
        **optional_kwargs,
    ):
        """
        创建并替换目标模块
        
        将原始线性层替换为 VeRA 适配层，或更新现有适配层。
        
        参数:
            vera_config: VeRA 配置对象
            adapter_name: adapter 名称
            target: 要替换的目标模块
            target_name: 目标模块的名称
            parent: 目标模块的父模块
            current_key: 当前键
            **optional_kwargs: 额外参数
        """
        if current_key is None:
            raise ValueError("Current Key 不应该是 `None`")

        r = vera_config.r
        bias = hasattr(target, "bias") and target.bias is not None
        kwargs = {
            "r": r,
            "vera_dropout": vera_config.vera_dropout,
            "fan_in_fan_out": vera_config.fan_in_fan_out,
            "init_weights": vera_config.init_weights,
            "loaded_in_8bit": getattr(self.model, "is_loaded_in_8bit", False),
            "loaded_in_4bit": getattr(self.model, "is_loaded_in_4bit", False),
        }
        kwargs["bias"] = bias

        if isinstance(target, Linear):
            # 如果目标已经是 VeRA 层，只需更新参数
            target.update_layer(
                adapter_name,
                self.vera_A,
                self.vera_B,
                r,
                vera_config.vera_dropout,
                vera_config.init_weights,
                d_initial=vera_config.d_initial,
            )
        else:
            # 创建新的 VeRA 层并替换
            new_module = self._create_new_module(vera_config, self.vera_A, self.vera_B, adapter_name, target, **kwargs)
            if adapter_name not in self.active_adapter:
                # 添加额外的 adapter：它不会自动可训练
                new_module.requires_grad_(False)
            self._replace_module(parent, target_name, new_module, target)

    @staticmethod
    def _create_new_module(vera_config, vera_A, vera_B, adapter_name, target, **kwargs):
        """
        创建新的 VeRA 模块
        
        根据目标模块的类型创建相应的 VeRA 适配层。
        支持标准 Linear 层、8-bit 量化层和 4-bit 量化层。
        
        参数:
            vera_config: VeRA 配置对象
            vera_A: 共享的随机投影矩阵 A
            vera_B: 共享的随机投影矩阵 B
            adapter_name: adapter 名称
            target: 目标模块
            **kwargs: 额外参数
            
        返回:
            新的 VeRA 适配层
            
        抛出:
            ValueError: 如果目标模块类型不支持
        """
        # 避免急切导入 bnb
        if is_bnb_available():
            import bitsandbytes as bnb

            from .bnb import Linear8bitLt

        if is_bnb_4bit_available():
            from .bnb import Linear4bit

        bias = kwargs.pop("bias", False)
        loaded_in_8bit = kwargs.get("loaded_in_8bit", False)
        loaded_in_4bit = kwargs.get("loaded_in_4bit", False)

        if isinstance(target, BaseTunerLayer):
            target_base_layer = target.get_base_layer()
        else:
            target_base_layer = target

        if loaded_in_8bit and isinstance(target_base_layer, bnb.nn.Linear8bitLt):
            # 8-bit 量化模型
            eightbit_kwargs = kwargs.copy()
            eightbit_kwargs.update(
                {
                    "has_fp16_weights": target_base_layer.state.has_fp16_weights,
                    "threshold": target_base_layer.state.threshold,
                    "index": target_base_layer.index,
                }
            )
            return Linear8bitLt(target, adapter_name, vera_A, vera_B, **eightbit_kwargs)
        elif loaded_in_4bit and isinstance(target_base_layer, bnb.nn.Linear4bit):
            # 4-bit 量化模型
            fourbit_kwargs = kwargs.copy()
            fourbit_kwargs.update(
                {
                    "compute_dtype": target_base_layer.compute_dtype,
                    "compress_statistics": target_base_layer.weight.compress_statistics,
                    "quant_type": target_base_layer.weight.quant_type,
                }
            )
            return Linear4bit(target, adapter_name, vera_A, vera_B, **fourbit_kwargs)
        elif isinstance(target_base_layer, torch.nn.Linear):
            # 标准 Linear 层
            if kwargs["fan_in_fan_out"]:
                warnings.warn(
                    "fan_in_fan_out 设置为 True，但目标模块是 `torch.nn.Linear`。"
                    "将 fan_in_fan_out 设置为 False。"
                )
                kwargs["fan_in_fan_out"] = vera_config.fan_in_fan_out = False
        elif isinstance(target_base_layer, Conv1D):
            # Conv1D 层（如 GPT-2）
            kwargs["is_target_conv_1d_layer"] = True
            if not kwargs["fan_in_fan_out"]:
                warnings.warn(
                    "fan_in_fan_out 设置为 False，但目标模块是 `Conv1D`。将 fan_in_fan_out 设置为 True。"
                )
                kwargs["fan_in_fan_out"] = vera_config.fan_in_fan_out = True
        else:
            raise ValueError(
                f"目标模块 {target} 不受支持。目前仅支持以下模块: "
                "`torch.nn.Linear`, `transformers.pytorch_utils.Conv1D`."
            )
        
        # 创建标准的 VeRA Linear 层
        new_module = Linear(
            target,
            vera_A,
            vera_B,
            adapter_name,
            bias=bias,
            d_initial=vera_config.d_initial,
            **kwargs,
        )

        return new_module
