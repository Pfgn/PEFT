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
VeRA (Vector-based Random Matrix Adaptation) 配置模块

VeRA 是一种参数高效微调方法，核心思想是：
- 使用固定的随机投影矩阵 A 和 B（不可训练）
- 只训练两个缩放向量 lambda_b 和 lambda_d
- 通过缩放向量来调整随机投影的效果

与 LoRA 的区别：
- LoRA: 训练完整的低秩矩阵 A 和 B
- VeRA: A 和 B 是固定的随机矩阵，只训练缩放向量

优势：
- 参数量极少（只需训练两个向量）
- 可以设置更大的秩 r（如 256 或 512），因为 A 和 B 不占用可训练参数

论文: https://huggingface.co/papers/2310.11454
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, Union

from peft.config import PeftConfig
from peft.utils import PeftType


@dataclass
class VeraConfig(PeftConfig):
    """
    VeRA 配置类
    
    存储 VeRA 适配器的配置参数。
    
    核心参数说明:
        r (int, 默认 256):
            VeRA 的参数维度（"秩"）。
            由于 VeRA 只训练缩放向量，A 和 B 是固定的随机矩阵，
            因此可以使用比 LoRA 更大的秩值（如 256、512），
            而不会显著增加可训练参数量。
            
        target_modules (Union[List[str], str]):
            要应用 VeRA 的模块名称列表。
            只支持线性层（nn.Linear）。
            例如: ['q_proj', 'v_proj'] 或正则表达式。
            
        projection_prng_key (int, 默认 0):
            用于初始化随机投影矩阵 A 和 B 的随机种子。
            使用相同的种子可以确保不同运行得到相同的随机矩阵，
            保证实验可复现性。
            
        save_projection (bool, 默认 True):
            是否在 checkpoint 中保存 vera_A 和 vera_B 投影矩阵。
            如果保存，checkpoint 会变大，但可以确保在任何系统上都能重新加载。
            如果不保存，加载时需要使用相同的 projection_prng_key 重新生成。
            
        vera_dropout (float):
            VeRA 层的 dropout 概率，用于正则化。
            
        d_initial (float, 默认 0.1):
            vera_lambda_d 向量的初始值。
            论文建议设置较小的值（<=0.1）以获得更好的效果。
            
        fan_in_fan_out (bool):
            如果目标层以 (fan_in, fan_out) 方式存储权重，设为 True。
            例如 GPT-2 的 Conv1D 层需要设为 True。
            
        bias (str):
            VeRA 的偏置类型。可选 'none'、'all' 或 'vera_only'。
            如果设为 'all' 或 'vera_only'，相应的偏置会在训练时更新。
            
        modules_to_save (List[str]):
            除了 VeRA 层之外，需要设置为可训练并保存的模块列表。
            例如分类任务中的 classifier/score 层。
            
        init_weights (bool):
            是否使用默认初始化初始化 VeRA 层权重。
            除非你知道自己在做什么，否则不要更改此设置。
            
        layers_to_transform (Union[List[int], int]):
            要转换的层索引。
            如果传入列表，只转换列表中指定的层。
            如果传入单个整数，只转换该索引处的层。
            
        layers_pattern (Optional[Union[List[str], str]]):
            层模式名称，仅在 layers_to_transform 不为 None 时使用。
            通常指向模型的 nn.ModuleList，如 'layers' 或 'h'。
    """

    r: int = field(default=256, metadata={"help": "Vera attention dimension"})

    target_modules: Optional[Union[list[str], str]] = field(
        default=None,
        metadata={
            "help": (
                "List of module names or regex expression of the module names to replace with Vera."
                "For example, ['q', 'v'] or '.*decoder.*(SelfAttention|EncDecAttention).*(q|v)$'. "
                "Only linear layers are supported."
            )
        },
    )
    projection_prng_key: int = field(
        default=0,
        metadata={
            "help": (
                "Vera PRNG init key. Used for initialising vera_A and vera_B for new models or when loading a "
                "checkpoint that did not include these projections."
            )
        },
    )
    save_projection: bool = field(
        default=True,
        metadata={
            "help": (
                "Whether to save the vera_A / vera_B projections in the state dict alongside per layer lambda_b / "
                "lambda_d weights. This will increase the size of the checkpoint, but guarantee that we can reload "
                "the checkpoint on all system configurations."
            )
        },
    )
    vera_dropout: float = field(default=0.0, metadata={"help": "Vera dropout"})
    d_initial: float = field(default=0.1, metadata={"help": "Initial init value for d vector."})
    fan_in_fan_out: bool = field(
        default=False,
        metadata={"help": "Set this to True if the layer to replace stores weight like (fan_in, fan_out)"},
    )
    bias: str = field(default="none", metadata={"help": "Bias type for Vera. Can be 'none', 'all' or 'vera_only'"})
    modules_to_save: Optional[list[str]] = field(
        default=None,
        metadata={
            "help": (
                "List of modules apart from Vera layers to be set as trainable and saved in the final checkpoint. For"
                " example, in Sequence Classification or Token Classification tasks, the final layer"
                " `classifier/score` are randomly initialized and as such need to be trainable and saved."
            )
        },
    )
    init_weights: bool = field(
        default=True,
        metadata={
            "help": (
                "Whether to initialize the weights of the Vera layers with their default initialization. Don't change "
                "this setting, except if you know exactly what you're doing."
            ),
        },
    )
    layers_to_transform: Optional[Union[list[int], int]] = field(
        default=None,
        metadata={
            "help": (
                "The layer indexes to transform, is this argument is specified, PEFT will transform only the layers"
                " indexes that are specified inside this list. If a single integer is passed, PEFT will transform only"
                " the layer at this index."
            )
        },
    )
    layers_pattern: Optional[Union[list[str], str]] = field(
        default=None,
        metadata={
            "help": (
                "The layer pattern name, used only if `layers_to_transform` is different to None and if the layer "
                "pattern is not in the common layers pattern. This should target the `nn.ModuleList` of the "
                "model, which is often called `'layers'` or `'h'`."
            )
        },
    )

    def __post_init__(self):
        super().__post_init__()
        self.peft_type = PeftType.VERA
        self.target_modules = (
            set(self.target_modules) if isinstance(self.target_modules, list) else self.target_modules
        )
        # check for layers_to_transform and layers_pattern
        if self.layers_pattern and not self.layers_to_transform:
            raise ValueError("When `layers_pattern` is specified, `layers_to_transform` must also be specified. ")
        if not self.save_projection:
            warnings.warn(
                "Specified to not save vera_A and vera_B within the state dictionary, instead they will be restored "
                "using the PRNG key store in `config.projection_prng_key`. Consider setting `config.save_projection` "
                "to `True` to guarantee restoring the checkpoint correctly on all system configurations."
            )
