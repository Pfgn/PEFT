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
UniLoRA 配置模块

UniLoRA (Universal Low-Rank Adaptation) 是一种统一的各种LoRA变体的参数高效微调框架。
该框架的核心思想是将LoRA参数空间flatten为一个高维向量R^D，然后通过一个投影矩阵P (R^{D×d}, d<<D)
从子空间R^d重建完整的LoRA参数。

与标准LoRA相比，UniLoRA只需要一个可训练的向量来重建整个LLM的LoRA参数，
实现了极高的参数效率（仅需0.52M参数即可在Gemma-7B上达到与标准LoRA相当的性能）。

关键特性：
1. 等距投影矩阵 - 实现全局参数共享，减少计算开销
2. 单一可训练向量 - 只需更新一个紧凑的向量即可适配整个模型
3. 与PEFT完全兼容 - 遵循标准PEFT接口，易于集成
"""

from dataclasses import dataclass, field
from typing import List, Optional, Union

from peft.config import PeftConfig
from peft.utils import PeftType


@dataclass
class UniLoRAConfig(PeftConfig):
    """
    UniLoRA配置类 - 存储UniLoRA适配器的配置参数
    
    该配置类继承自PeftConfig，包含了UniLoRA方法所需的所有超参数。
    UniLoRA的核心思想是通过一个紧凑的可训练向量θ_d (长度为d)，
    乘以一个固定的稀疏等距投影矩阵P (D×d, D是所有LoRA参数的总维度)，
    来重建完整的LoRA参数θ_D (长度为D)。
    
    论文: https://arxiv.org/abs/2506.00799

    参数说明:
        r (int): 
            LoRA增量矩阵的秩(rank)。这个秩决定了每个adapter层中低秩矩阵的维度。
            较大的r值会增加模型容量但也增加参数量。
            
        target_modules (Union[List[str], str]):
            要应用adapter的模块名称。如果指定此参数，只有名称匹配的模块会被替换。
            - 传入字符串时：执行正则表达式匹配
            - 传入字符串列表时：执行精确匹配或检查模块名是否以任意一个字符串结尾
            - 传入'all-linear'：选择所有线性/Conv1D模块（不包括输出层）
            - 如果未指定：根据模型架构自动选择。如果架构未知，会抛出错误。
            
        unilora_dropout (float):
            UniLoRA层的dropout概率。用于正则化，可以防止过拟合。
            
        fan_in_fan_out (bool):
            如果要替换的层以(fan_in, fan_out)方式存储权重，设置为True。
            例如：gpt-2使用的Conv1D就是以这种方式存储权重。
            
        bias (str):
            UniLoRA的偏置类型。可以是'none'、'all'或'unilora_only'。
            如果是'all'或'unilora_only'，相应的偏置会在训练时更新。
            请注意，这意味着即使禁用adapter，模型也不会产生与基础模型相同的输出。
            
        modules_to_save (List[str]):
            除了UniLoRA层之外，需要设置为可训练并保存在最终checkpoint中的模块列表。
            例如，在序列分类或标记分类任务中，最终层(classifier/score)是随机初始化的，
            因此需要设置为可训练并保存。
            
        init_theta_d_bound (float):
            向量库初始化为-init_theta_d_bound到init_theta_d_bound之间的均匀分布。
            避免使用全零初始化向量库，以防止梯度为零。通常使用较小的值（如0.02）效果较好。
            使用较大的值可能导致训练不稳定。
            
        init_logits_std (float):
            logits以标准差为init_logits_std的正态分布初始化。默认为0.1。
            
        layers_to_transform (Union[List[int], int]):
            要转换的层索引。如果传入整数列表，将只转换列表中指定的层索引。
            如果传入单个整数，将只转换该索引处的层。
            
        layers_pattern (str):
            层模式名称，仅在layers_to_transform不为None时使用。
    """

    r: int = field(default=4, metadata={"help": "The rank of incremental matrices."})
    proj_seed: int = field(
        default=42,
        metadata={"help": "Random seed for initializing the projection matrix."}
    )
    theta_d_length: int = field(
        default=256,
        metadata={
            "help": "The length of the vectors in the vector bank. The length of the vectors should be divisible by "
            "the hidden dimension of the model."
        },
    )
    target_modules: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={
            "help": (
                "List of module names or regex expression of the module names to replace with LoRA."
                "For example, ['q', 'v'] or '.*decoder.*(SelfAttention|EncDecAttention).*(q|v)$'."
                "This can also be a wildcard 'all-linear' which matches all linear/Conv1D layers except the output layer."
                "If not specified, modules will be chosen according to the model architecture, If the architecture is "
                "not known, an error will be raised -- in this case, you should specify the target modules manually."
            )
        },
    )
    unilora_dropout: float = field(default=0.0, metadata={"help": "UniLoRA dropout"})
    fan_in_fan_out: bool = field(
        default=False,
        metadata={"help": "Set this to True if the layer to replace stores weight like (fan_in, fan_out)"},
    )
    bias: str = field(default="none", metadata={"help": "Bias type for UniLoRA. Can be 'none', 'all' or 'unilora_only'"})
    modules_to_save: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": (
                "List of modules apart from UniLoRA layers to be set as trainable and saved in the final checkpoint. For"
                " example, in Sequence Classification or Token Classification tasks, the final layer"
                " `classifier/score` are randomly initialized and as such need to be trainable and saved."
            )
        },
    )
    init_theta_d_bound: float = field(
        default=0.02,
        metadata={
            "help": (
                "The vector bank is initialized with a uniform distribution between -init_theta_d_bound and"
                " init_theta_d_bound. Avoid initializing the vector bank with all zeros to prevent zero gradients."
                " A small value, such as 0.02, is typically effective. Initializing with a large value may cause"
                " training instability."
            ),
        },
    )
    layers_to_transform: Optional[Union[List[int], int]] = field(
        default=None,
        metadata={
            "help": "The layer indexes to transform, is this argument is specified, PEFT will transform only the layers indexes that are specified inside this list. If a single integer is passed, PEFT will transform only the layer at this index. "
            "This only works when target_modules is a list of str."
        },
    )
    layers_pattern: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={
            "help": "The layer pattern name, used only if `layers_to_transform` is different to None and if the layer pattern is not in the common layers pattern."
            "This only works when target_modules is a list of str."
        },
    )

    def __post_init__(self):
        self.peft_type = PeftType.UNILORA
        self.target_modules = (
            set(self.target_modules) if isinstance(self.target_modules, list) else self.target_modules
        )
