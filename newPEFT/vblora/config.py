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
vbLoRA (Vector-Based LoRA) 配置模块

vbLoRA 是一种参数高效微调方法，核心思想是：
- 使用向量库（vector bank）存储一组可训练的向量
- 通过 Top-K 选择和 Softmax 加权，从向量库中组合出低秩矩阵 A 和 B
- 相比标准 LoRA，vbLoRA 可以显著减少参数数量，同时保持或提升性能

核心参数：
- num_vectors: 向量库中向量的数量
- vector_length: 每个向量的长度
- topk: 从向量库中选择多少个向量进行组合

论文: https://huggingface.co/papers/2405.15179
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union

from peft.config import PeftConfig
from peft.utils import PeftType


@dataclass
class VBLoRAConfig(PeftConfig):
    """
    vbLoRA 配置类
    
    存储 vbLoRA 适配器的配置参数。
    
    核心参数说明：
        r (int, 默认 4):
            增量矩阵的秩（rank）。
            
        num_vectors (int, 默认 256):
            向量库中向量的数量。模型越大，建议使用越大的值。
            
        vector_length (int, 默认 256):
            向量库中每个向量的长度。
            注意：vector_length 必须能被模型的隐藏层维度整除。
            
        topk (int, 默认 2):
            Top-K 选择的 K 值。从向量库中选择 K 个向量进行加权组合。
            较大的 K 值会增加保存模型的大小。
            实践中，K=2 通常能提供最佳的性能和参数效率平衡。
            
        target_modules (Union[List[str], str]):
            要应用 adapter 的模块名称列表。
            可以是字符串（正则匹配）或字符串列表。
            如果设为 'all-linear'，则选择所有线性/Conv1D 层（不包括输出层）。
            
        exclude_modules (Optional[Union[List[str], str]]):
            要排除的模块名称列表。
            
        save_only_topk_weights (bool, 默认 False):
            是否只保存 Top-K 权重。
            设为 True 可以显著减少存储空间，但保存的模型只能用于合并或推理，
            不能用于恢复训练。
            
        vblora_dropout (float):
            vbLoRA 层的 dropout 概率。
            
        fan_in_fan_out (bool):
            如果目标层以 (fan_in, fan_out) 方式存储权重，设为 True。
            例如 GPT-2 的 Conv1D 层需要设为 True。
            
        bias (str):
            vbLoRA 的偏置类型。可选 'none'、'all' 或 'vblora_only'。
            
        modules_to_save (List[str]):
            除了 vbLoRA 层之外，需要设置为可训练并保存的模块列表。
            
        init_vector_bank_bound (float, 默认 0.02):
            向量库的初始化范围 [-bound, bound]。
            避免使用全零初始化以防止零梯度。
            小值（如 0.02）通常效果较好，大值可能导致训练不稳定。
            
        init_logits_std (float, 默认 0.1):
            logits 的标准差初始化值，使用正态分布 N(0, std)。
            
        layers_to_transform (Union[List[int], int]):
            要转换的层索引。
            
        layers_pattern (Optional[Union[List[str], str]]):
            层模式名称，仅在 layers_to_transform 不为 None 时使用。
    """

    r: int = field(default=4, metadata={"help": "The rank of incremental matrices."})
    num_vectors: int = field(
        default=256,
        metadata={"help": "Number of vectors in the vector bank. Use higher values when the model size increases."},
    )
    vector_length: int = field(
        default=256,
        metadata={
            "help": "The length of the vectors in the vector bank. The length of the vectors should be divisible by "
            "the hidden dimension of the model."
        },
    )
    topk: int = field(
        default=2,
        metadata={
            "help": "The K value for top-K selection. A larger value of K increases the size of the saved model. "
            "In practice, setting K=2 typically provides the best performance and parameter efficiency. "
            "For more details, refer to the discussion in the paper."
        },
    )
    target_modules: Optional[Union[list[str], str]] = field(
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
    exclude_modules: Optional[Union[list[str], str]] = field(
        default=None,
        metadata={"help": "List of module names or regex expression of the module names to exclude from VBLoRA."},
    )
    save_only_topk_weights: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to only save the topk weights. Setting `save_only_topk_weights = True` significantly reduces "
                "storage space. However, models saved in this mode can be used for merging or inference only, not for "
                "resuming training."
            )
        },
    )
    vblora_dropout: float = field(default=0.0, metadata={"help": "VBLoRA dropout"})
    fan_in_fan_out: bool = field(
        default=False,
        metadata={"help": "Set this to True if the layer to replace stores weight like (fan_in, fan_out)"},
    )
    bias: str = field(default="none", metadata={"help": "Bias type for VBLoRA. Can be 'none', 'all' or 'vblora_only'"})
    modules_to_save: Optional[list[str]] = field(
        default=None,
        metadata={
            "help": (
                "List of modules apart from VBLoRA layers to be set as trainable and saved in the final checkpoint. For"
                " example, in Sequence Classification or Token Classification tasks, the final layer"
                " `classifier/score` are randomly initialized and as such need to be trainable and saved."
            )
        },
    )
    init_vector_bank_bound: float = field(
        default=0.02,
        metadata={
            "help": (
                "The vector bank is initialized with a uniform distribution between -init_vector_bank_bound and"
                " init_vector_bank_bound. Avoid initializing the vector bank with all zeros to prevent zero gradients."
                " A small value, such as 0.02, is typically effective. Initializing with a large value may cause"
                " training instability."
            ),
        },
    )
    init_logits_std: float = field(
        default=0.1,
        metadata={
            "help": (
                "The logits are initialized with a normal distribution with a standard deviation of init_logits_std. "
                "Default value 0.1 typically works well."
            ),
        },
    )
    layers_to_transform: Optional[Union[list[int], int]] = field(
        default=None,
        metadata={
            "help": "The layer indexes to transform, is this argument is specified, PEFT will transform only the layers indexes that are specified inside this list. If a single integer is passed, PEFT will transform only the layer at this index. "
            "This only works when target_modules is a list of str. This should target the `nn.ModuleList` of the "
            "model, which is often called `'layers'` or `'h'`."
        },
    )
    layers_pattern: Optional[Union[list[str], str]] = field(
        default=None,
        metadata={
            "help": "The layer pattern name, used only if `layers_to_transform` is different to None and if the layer pattern is not in the common layers pattern."
            "This only works when target_modules is a list of str."
        },
    )

    def __post_init__(self):
        super().__post_init__()
        self.peft_type = PeftType.VBLORA
        self.target_modules = (
            set(self.target_modules) if isinstance(self.target_modules, list) else self.target_modules
        )
        self.exclude_modules = (
            set(self.exclude_modules) if isinstance(self.exclude_modules, list) else self.exclude_modules
        )
        # check for layers_to_transform and layers_pattern
        if self.layers_pattern and not self.layers_to_transform:
            raise ValueError("When `layers_pattern` is specified, `layers_to_transform` must also be specified. ")
