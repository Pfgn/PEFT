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
vbLoRA (Vector-Based LoRA) 模型模块

本模块实现了 vbLoRA 模型的核心逻辑，包括：
1. VBLoRAModel - vbLoRA 模型类，负责将 vbLoRA 适配器注入到预训练模型中

vbLoRA 模型的特点：
- 使用向量库（vector bank）存储一组可训练的向量
- 所有适配层共享同一个向量库
- 每个适配层有自己的 logits，用于从向量库中组合出低秩矩阵
- 通过 Top-K 选择和 Softmax 加权实现向量的动态组合

论文: https://huggingface.co/papers/2405.15179
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D

from peft.tuners.tuners_utils import BaseTuner, BaseTunerLayer
from peft.utils import TRANSFORMERS_MODELS_TO_VBLORA_TARGET_MODULES_MAPPING

from .config import VBLoRAConfig
from .layer import Linear, VBLoRALayer


class VBLoRAModel(BaseTuner):
    """
    vbLoRA 模型类
    
    从预训练的 transformers 模型创建 vbLoRA 适配模型。
    
    核心职责：
    1. 初始化全局共享的向量库（vector bank）
    2. 遍历模型，找到目标模块
    3. 将目标模块替换为 vbLoRA 适配层
    4. 管理所有适配层的 logits
    
    参数:
        model: 要适配的预训练模型
        config: vbLoRA 配置对象
        adapter_name: adapter 名称，默认为 "default"
        low_cpu_mem_usage: 是否在 meta 设备上创建空的 adapter 权重，用于加速加载
        
    返回:
        带有 vbLoRA 适配器的模型
        
    示例:
        >>> from transformers import AutoModelForCausalLM
        >>> from peft import VBLoRAConfig, get_peft_model
        
        >>> base_model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m")
        >>> config = VBLoRAConfig(
        ...     task_type="SEQ_CLS",
        ...     r=4,
        ...     target_modules=["fc1", "fc2", "k_proj", "out_proj", "q_proj", "v_proj"],
        ...     num_vectors=60,
        ...     vector_length=256,
        ...     save_only_topk_weights=True,
        ... )
        >>> model = get_peft_model(base_model, config)
    
    属性:
        - model: 要适配的基础模型
        - peft_config: vbLoRA 配置对象
        - vblora_vector_bank: 共享的向量库，shape: (num_vectors, vector_length)
    """

    prefix: str = "vblora_"
    tuner_layer_cls = VBLoRALayer
    target_module_mapping = TRANSFORMERS_MODELS_TO_VBLORA_TARGET_MODULES_MAPPING

    def _init_vblora_vector_bank(self, config: VBLoRAConfig, adapter_name: str) -> None:
        """
        初始化向量库
        
        使用均匀分布初始化向量库，范围 [-init_vector_bank_bound, init_vector_bank_bound]。
        
        参数:
            config: vbLoRA 配置对象
            adapter_name: adapter 名称
        """
        vblora_vector_bank = torch.zeros(config.num_vectors, config.vector_length)
        torch.nn.init.uniform_(vblora_vector_bank, -config.init_vector_bank_bound, config.init_vector_bank_bound)
        self.vblora_vector_bank[adapter_name] = vblora_vector_bank

    def _pre_injection_hook(self, model: nn.Module, config: VBLoRAConfig, adapter_name: str) -> None:
        """
        在注入 adapter 之前的钩子函数
        
        在替换模块之前初始化向量库的 ParameterDict。
        """
        self.vblora_vector_bank = nn.ParameterDict({})

    def _create_and_replace(
        self,
        vblora_config,
        adapter_name,
        target,
        target_name,
        parent,
        current_key,
    ):
        """
        创建并替换目标模块
        
        将原始线性层替换为 vbLoRA 适配层，或更新现有适配层。
        
        参数:
            vblora_config: vbLoRA 配置对象
            adapter_name: adapter 名称
            target: 要替换的目标模块
            target_name: 目标模块的名称
            parent: 目标模块的父模块
            current_key: 当前键
        """
        if current_key is None:
            raise ValueError("Current Key 不应该是 `None`")

        bias = hasattr(target, "bias") and target.bias is not None
        kwargs = {
            "fan_in_fan_out": vblora_config.fan_in_fan_out,
            "bias": bias,
        }
        self._init_vblora_vector_bank(vblora_config, adapter_name)
        # TODO: 添加量化支持

        if isinstance(target, Linear):
            # 如果目标已经是 vbLoRA 层，只需更新参数
            target.update_layer(
                adapter_name=adapter_name,
                vblora_vector_bank=self.vblora_vector_bank,
                r=vblora_config.r,
                topk=vblora_config.topk,
                num_vectors=vblora_config.num_vectors,
                vector_length=vblora_config.vector_length,
                vblora_dropout=vblora_config.vblora_dropout,
                init_logits_std=vblora_config.init_logits_std,
            )
        else:
            # 创建新的 vbLoRA 层并替换
            new_module = self._create_new_module(
                vblora_config=vblora_config,
                vblora_vector_bank=self.vblora_vector_bank,
                adapter_name=adapter_name,
                target=target,
                **kwargs,
            )
            if adapter_name not in self.active_adapter:
                # 添加额外的 adapter：它不会自动可训练
                new_module.requires_grad_(False)
            self._replace_module(parent, target_name, new_module, target)

    @staticmethod
    def _create_new_module(vblora_config, vblora_vector_bank, adapter_name, target, **kwargs):
        """
        创建新的 vbLoRA 模块
        
        根据目标模块的类型创建相应的 vbLoRA 适配层。
        
        参数:
            vblora_config: vbLoRA 配置对象
            vblora_vector_bank: 共享的向量库
            adapter_name: adapter 名称
            target: 目标模块
            **kwargs: 额外参数
            
        返回:
            新的 vbLoRA 适配层
            
        抛出:
            ValueError: 如果目标模块类型不支持
        """
        if isinstance(target, BaseTunerLayer):
            target_base_layer = target.get_base_layer()
        else:
            target_base_layer = target

        if isinstance(target_base_layer, torch.nn.Linear):
            # 标准 Linear 层
            if kwargs["fan_in_fan_out"]:
                warnings.warn(
                    "fan_in_fan_out 设置为 True，但目标模块是 `torch.nn.Linear`。"
                    "将 fan_in_fan_out 设置为 False。"
                )
                kwargs["fan_in_fan_out"] = vblora_config.fan_in_fan_out = False
        elif isinstance(target_base_layer, Conv1D):
            # Conv1D 层（如 GPT-2）
            kwargs["is_target_conv_1d_layer"] = True
            if not kwargs["fan_in_fan_out"]:
                warnings.warn(
                    "fan_in_fan_out 设置为 False，但目标模块是 `Conv1D`。将 fan_in_fan_out 设置为 True。"
                )
                kwargs["fan_in_fan_out"] = vblora_config.fan_in_fan_out = True
        else:
            raise ValueError(
                f"目标模块 {target} 不受支持。目前仅支持以下模块: "
                "`torch.nn.Linear`, `transformers.pytorch_utils.Conv1D`."
            )
        
        # 创建标准的 vbLoRA Linear 层
        new_module = Linear(
            base_layer=target,
            vblora_vector_bank=vblora_vector_bank,
            adapter_name=adapter_name,
            r=vblora_config.r,
            num_vectors=vblora_config.num_vectors,
            vector_length=vblora_config.vector_length,
            topk=vblora_config.topk,
            vblora_dropout=vblora_config.vblora_dropout,
            init_logits_std=vblora_config.init_logits_std,
            **kwargs,
        )

        return new_module

    def get_nb_savable_parameters(self, adapter="default") -> tuple[int, int]:
        """
        获取可保存的参数数量
        
        计算 vbLoRA 参数和其他可保存参数的数量。
        如果设置了 save_only_topk_weights=True，会计算压缩后的参数数量。
        
        参数:
            adapter: adapter 名称，默认为 "default"
            
        返回:
            (vbLoRA 参数数量, 其他参数数量) 的元组
        """
        logits_params = 0
        vector_bank_params = 0
        other_params = 0
        for name, param in self.named_parameters():
            if "vblora_logits" in name:
                logits_params += param.numel()
            elif "vblora_vector_bank" in name:
                vector_bank_params += param.numel()
            elif param.requires_grad:
                other_params += param.numel()
        
        if self.peft_config[adapter].save_only_topk_weights:
            # 如果只保存 topk 权重，计算压缩后的参数数量
            num_vectors = self.peft_config[adapter].num_vectors
            # factor 用于计算 float32 等效参数数量
            if num_vectors < 2**8:
                factor = 0.25  # 使用 int8 存储索引
            elif num_vectors < 2**15:
                factor = 0.5   # 使用 int16 存储索引
            elif num_vectors < 2**31:
                factor = 1     # 使用 int32 存储索引
            else:
                factor = 2     # 使用 int64 存储索引
            
            # 计算 topk 权重参数数量（只保存 topk-1 个权重，因为 softmax 权重和为 1）
            topk_weight_params = (
                logits_params / self.peft_config[adapter].num_vectors * (self.peft_config[adapter].topk - 1)
            )
            # 计算 topk 索引参数数量
            topk_indices_params = (
                logits_params / self.peft_config[adapter].num_vectors * self.peft_config[adapter].topk * factor
            )
            vblora_params = int(vector_bank_params + topk_weight_params + topk_indices_params)
        else:
            # 保存所有参数
            vblora_params = vector_bank_params + logits_params
        return vblora_params, other_params

    def print_savable_parameters(self) -> None:
        """
        打印可保存的参数数量
        
        打印 vbLoRA 参数和总可保存参数的数量。
        """
        vblora_params, other_params = self.get_nb_savable_parameters()
        print(
            f"VB-LoRA 待保存参数 (float32 等效): {vblora_params:,d} "
            f"|| 总待保存参数: {(vblora_params + other_params):,d}"
        )
