from __future__ import annotations
import warnings
import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D
from peft.tuners.tuners_utils import BaseTuner, BaseTunerLayer
# 假设你有这个映射，如果没有可以像 VBLoRA 那样导入或定义
from peft.utils import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING 
from .config import UniLoRAConfig
from .layer import Linear, UniLoRALayer

class UniLoRAModel(BaseTuner):
    """
    UniLoRA模型实现类
    
    继承自BaseTuner，是UniLoRA适配器的核心实现类。
    负责将预训练的Transformer模型转换为UniLoRA适配版本。
    
    核心功能：
    1. 初始化共享的向量库参数(theta_d)
    2. 生成全局均匀分布的索引映射
    3. 计算并分配归一化因子(scales)
    4. 替换模型中的线性层为UniLoRA层
    
    关键技术细节：
    - 使用等距投影矩阵实现全局参数共享
    - 索引生成保证每个向量在全局范围内被均匀使用
    - 归一化因子基于索引使用频率计算，确保数值稳定性
    
    属性说明:
        prefix: PEFT内部使用的adapter前缀标识
        tuner_layer_cls: 指定tuner使用的层类(UniLoRALayer)
        target_module_mapping: 模型到目标模块的映射
        unilora_theta_d: 共享的可训练向量库参数
    """
    
    prefix: str = "unilora_"
    # 指定 Layer 类，BaseTuner 需要用它来识别层
    tuner_layer_cls = UniLoRALayer 
    # 如果你有 UniLoRA 特定的映射，请替换这里，否则通常复用 LoRA 的映射
    target_module_mapping = TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING

    def __init__(self, model, config, adapter_name, low_cpu_mem_usage: bool = False) -> None:
        """
        初始化UniLoRA模型
        
        继承自BaseTuner的初始化方法，并添加UniLoRA特有的逻辑：
        1. 统计所有UniLoRA层所需的索引总数
        2. 生成全局均匀分布的索引
        3. 分配索引到每一层
        4. 计算并应用归一化因子
        
        参数:
            model: 预训练的Transformer模型
            config: UniLoRA配置字典
            adapter_name: adapter名称
            low_cpu_mem_usage: 是否使用低CPU内存模式
        """
        super().__init__(model, config, adapter_name, low_cpu_mem_usage=low_cpu_mem_usage)
        
        # --- UniLoRA 特有的初始化逻辑 (全局哈希索引分配) ---
        # 1. 统计所需的总索引数量 (使用新的 indices 变量)
        LoRA_para_cnt = 0
        for name, module in model.named_modules():
             if isinstance(module, UniLoRALayer):
               LoRA_para_cnt += module.unilora_indices_A[adapter_name].numel()
               LoRA_para_cnt += module.unilora_indices_B[adapter_name].numel()
        
        # 2. 生成全局均匀分布的索引
        theta_d_length = config[adapter_name].theta_d_length
        proj_seed = config[adapter_name].proj_seed
        all_elements = self.generate_index(LoRA_para_cnt,theta_d_length,proj_seed)
        pointer = 0
        
        # 3. 将生成的索引分配回每一层 (替换掉初始化的随机索引)
        for name, module in model.named_modules():
            if isinstance(module, UniLoRALayer):
                # 处理 A 矩阵的索引
                param_numel = module.unilora_indices_A[adapter_name].numel()
                chunk = all_elements[pointer: pointer + param_numel]
                module.unilora_indices_A[adapter_name] = chunk.view_as(module.unilora_indices_A[adapter_name]).clone()
                pointer += param_numel
                
                # 处理 B 矩阵的索引
                param_numel = module.unilora_indices_B[adapter_name].numel()
                chunk = all_elements[pointer: pointer + param_numel]
                module.unilora_indices_B[adapter_name] = chunk.view_as(module.unilora_indices_B[adapter_name]).clone()
                pointer += param_numel
        
        assert pointer == len(all_elements)
        
        # 4. 计算每个索引的使用频率，用于归一化 (Scales)
        # 使用频率的平方根倒数作为归一化因子，确保数值稳定性
        counts = torch.bincount(all_elements, minlength=theta_d_length) 
        sqrt_counts = 1/torch.sqrt(counts.float()) 
        
        index_ls = []
        for name, module in model.named_modules():
             if isinstance(module, UniLoRALayer):
               index_ls.append(module.unilora_indices_A[adapter_name].long())
               index_ls.append(module.unilora_indices_B[adapter_name].long())
        
        # 根据每一层实际使用的索引，提取对应的 scale 因子
        norm_factors = [sqrt_counts[t] for t in index_ls]
        
        # 5. 更新每一层的 Scales (原 Norm)
        uni_modules = [m for m in self.modules() if isinstance(m, UniLoRALayer)]
        # zip(*[iter(norm_factors)] * 2) 会把列表两两配对 (scale_A, scale_B)
        for module, (scale_a, scale_b) in zip(uni_modules, zip(*[iter(norm_factors)] * 2)):
            module.update_norm(adapter_name, scale_a, scale_b)

    def generate_index(self, LoRA_para_cnt, theta_d_length, proj_seed):
        """
        生成全局均匀分布的索引
        
        这是UniLoRA实现等距投影的关键步骤：
        - 将所有LoRA参数位置均匀映射到向量库的各个位置
        - 使用固定随机种子确保可复现性
        
        参数:
            LoRA_para_cnt: LoRA参数总数
            theta_d_length: 向量库长度
            proj_seed: 随机种子
            
        返回:
            均匀分布的索引张量
        """
        import numpy as np
        total_length = LoRA_para_cnt
        num_unique = theta_d_length
        base_count = total_length // num_unique
        remaining = total_length % num_unique
        rng = np.random.default_rng(proj_seed)
        data = np.repeat(np.arange(num_unique), base_count)
        if remaining > 0:
            extras = rng.choice(num_unique, size=remaining, replace=False)
            data = np.concatenate([data, extras])
        rng.shuffle(data)
        return torch.tensor(data)

    def _init_unilora_theta_d(self, config: UniLoRAConfig, adapter_name: str) -> None:
        """
        初始化共享向量库参数
        
        创建一个可训练的向量库参数theta_d，用于存储所有LoRA参数的基向量。
        初始化为均匀分布的小数值，避免全零初始化导致梯度为零。
        
        参数:
            config: UniLoRA配置
            adapter_name: adapter名称
        """
        unilora_theta_d = torch.zeros(config.theta_d_length)
        torch.nn.init.uniform_(unilora_theta_d, -config.init_theta_d_bound, config.init_theta_d_bound)
        self.unilora_theta_d[adapter_name] = unilora_theta_d

    def _pre_injection_hook(self, model: nn.Module, config: UniLoRAConfig, adapter_name: str) -> None:
        """
        预注入钩子函数
        
        在向模型注入adapter之前调用，用于初始化共享参数存储。
        
        参数:
            model: 目标模型
            config: UniLoRA配置
            adapter_name: adapter名称
        """
        self.unilora_theta_d = nn.ParameterDict({})
        

    def _create_and_replace(
        self,
        unilora_config,
        adapter_name,
        target,
        target_name,
        parent,
        current_key,
    ):
        """
        创建并替换模型层为UniLoRA层
        
        将模型中的标准线性层替换为UniLoRA适配层。
        这是PEFT框架的核心机制之一。
        
        参数:
            unilora_config: UniLoRA配置
            adapter_name: adapter名称
            target: 目标模块
            target_name: 目标模块名称
            parent: 父模块
            current_key: 当前模块路径键
        """
        if current_key is None:
            raise ValueError("Current Key shouldn't be `None`")
        bias = hasattr(target, "bias") and target.bias is not None
        kwargs = {
            "fan_in_fan_out": unilora_config.fan_in_fan_out,
            "bias": bias,
        }
        self._init_unilora_theta_d(unilora_config, adapter_name)
        
        if isinstance(target, Linear):
            target.update_layer(
                adapter_name=adapter_name,
                unilora_theta_d=self.unilora_theta_d,
                r=unilora_config.r,
                theta_d_length=unilora_config.theta_d_length,
                unilora_dropout=unilora_config.unilora_dropout,
            )
        else:
            new_module = self._create_new_module(
                unilora_config=unilora_config,
                unilora_theta_d=self.unilora_theta_d,
                adapter_name=adapter_name,
                target=target,
                **kwargs,
            )
            if adapter_name not in self.active_adapter:
                new_module.requires_grad_(False)
            self._replace_module(parent, target_name, new_module, target)

    @staticmethod
    def _create_new_module(unilora_config, unilora_theta_d, adapter_name, target, **kwargs):
        """
        创建新的UniLoRA模块
        
        根据目标模块的类型创建对应的UniLoRA适配层。
        支持nn.Linear和Conv1D两种类型的线性层。
        
        参数:
            unilora_config: UniLoRA配置
            unilora_theta_d: 共享向量库
            adapter_name: adapter名称
            target: 目标模块
            **kwargs: 额外参数
            
        返回:
            新的UniLoRA模块
        """
        if isinstance(target, BaseTunerLayer):
            target_base_layer = target.get_base_layer()
        else:
            target_base_layer = target
        
        if isinstance(target_base_layer, torch.nn.Linear):
            if kwargs["fan_in_fan_out"]:
                warnings.warn(
                    "fan_in_fan_out is set to True but the target module is `torch.nn.Linear`. "
                    "Setting fan_in_fan_out to False."
                )
                kwargs["fan_in_fan_out"] = unilora_config.fan_in_fan_out = False
        elif isinstance(target_base_layer, Conv1D):
            kwargs["is_target_conv_1d_layer"] = True
            if not kwargs["fan_in_fan_out"]:
                warnings.warn(
                    "fan_in_fan_out is set to False but the target module is `Conv1D`. "
                    "Setting fan_in_fan_out to True."
                )
                kwargs["fan_in_fan_out"] = unilora_config.fan_in_fan_out = True
        else:
            raise ValueError(
                f"Target module {target} is not supported. Currently, only the following modules are supported: "
                "`torch.nn.Linear`, `transformers.pytorch_utils.Conv1D`."
            )
        new_module = Linear(
            base_layer=target,
            unilora_theta_d=unilora_theta_d,
            adapter_name=adapter_name,
            r=unilora_config.r,
            theta_d_length=unilora_config.theta_d_length,
            unilora_dropout=unilora_config.unilora_dropout,
            **kwargs,
        )
        return new_module

    def get_nb_savable_parameters(self, adapter="default") -> tuple[int, int]:
        """
        获取可保存的参数数量
        
        返回UniLoRA模型中需要保存的参数数量统计：
        - theta_d_params: 向量库参数数量（UniLoRA的核心可训练参数）
        - other_params: 索引和缩放因子等辅助参数数量
        
        参数:
            adapter: adapter名称
            
        返回:
            (theta_d_params, other_params): 元组，包含向量库参数和辅助参数数量
        """
        theta_d_params = 0
        other_params = 0
        for name, param in self.named_parameters():
            if "unilora_theta_d" in name:
                theta_d_params += param.numel()
            # 【修改】更新为检查 indices 和 scales
            elif "unilora_indices" in name:
                other_params += param.numel()
            elif "unilora_scales" in name:
                other_params += param.numel()
       
        unilora_params = theta_d_params 
        return unilora_params, other_params

    def print_savable_parameters(self) -> None:
        """
        打印可保存参数信息
        
        打印UniLoRA模型需要保存的参数数量摘要，
        包括向量库参数和总参数数量（以float32为基准）。
        """
        unilora_params, other_params = self.get_nb_savable_parameters()
        print(
            f"Uni-LoRA params to-be-saved (float32-equivalent): {unilora_params:,d} "
            f"|| total params to-be-saved: {(unilora_params + other_params):,d}"
        )