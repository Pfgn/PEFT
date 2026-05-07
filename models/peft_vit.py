import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
try:
    import bitsandbytes as bnb
except Exception:
    bnb = None

from clip.model import VisionTransformer as CLIP_ViT
from timm.models.vision_transformer import VisionTransformer as ViT

from .peft_modules import *

def generate_unilora_indices(total_length, theta_d_length, proj_seed):
    """
    生成全局均匀分布的 UniLoRA 索引。

    作用：
    1. 将所有 LoRA 参数位置均匀映射到共享向量库。
    2. 使用固定随机种子，保证可复现。

    参数:
        total_length: LoRA 参数总数
        theta_d_length: 向量库长度
        proj_seed: 随机种子

    返回:
        一维索引张量，长度为 total_length
    """
    if theta_d_length is None or int(theta_d_length) <= 0:
        raise ValueError(f"unilora_theta_d_length must be a positive integer, got {theta_d_length}")
    if total_length < 0:
        raise ValueError(f"total_length must be >= 0, got {total_length}")

    base_count = total_length // theta_d_length
    remaining = total_length % theta_d_length
    rng = np.random.default_rng(proj_seed)
    data = np.repeat(np.arange(theta_d_length), base_count)
    if remaining > 0:
        extras = rng.choice(theta_d_length, size=remaining, replace=False)
        data = np.concatenate([data, extras])
    rng.shuffle(data)
    return torch.tensor(data)

class ViT_Tuner(nn.Module):
    """ All instance variables in this class will be optimized.
    """
    def __init__(self, cfg, vit_model, num_classes, selected_layers=None):
        super().__init__()

        if isinstance(vit_model, CLIP_ViT):
            n_layers = len(vit_model.transformer.resblocks)
            emb_dim = vit_model.positional_embedding.shape[1]
            seq_len = vit_model.positional_embedding.shape[0]
            patch_size = vit_model.conv1.kernel_size
            dtype = vit_model.conv1.weight.dtype

            blocks = vit_model.transformer.resblocks

            get_attn_in_weight = lambda i: blocks[i].attn.in_proj_weight
            get_attn_in_bias = lambda i: blocks[i].attn.in_proj_bias
            get_attn_out_weight = lambda i: blocks[i].attn.out_proj.weight
            get_attn_out_bias = lambda i: blocks[i].attn.out_proj.bias
            get_mlp_in_weight = lambda i: blocks[i].mlp[0].weight
            get_mlp_in_bias = lambda i: blocks[i].mlp[0].bias
            get_mlp_out_weight = lambda i: blocks[i].mlp[2].weight
            get_mlp_out_bias = lambda i: blocks[i].mlp[2].bias

            attn_in_dim = get_attn_in_bias(0).shape[0]
            attn_out_dim = get_attn_out_bias(0).shape[0]
            mlp_in_dim = get_mlp_in_bias(0).shape[0]
            mlp_out_dim = get_mlp_out_bias(0).shape[0]

        elif isinstance(vit_model, ViT):
            n_layers = len(vit_model.blocks)
            emb_dim = vit_model.pos_embed.shape[2]
            seq_len = vit_model.pos_embed.shape[1]
            patch_size = vit_model.patch_embed.proj.kernel_size
            dtype = vit_model.patch_embed.proj.weight.dtype

            blocks = vit_model.blocks

            get_attn_in_weight = lambda i: blocks[i].attn.qkv.weight
            get_attn_in_bias = lambda i: blocks[i].attn.qkv.bias
            get_attn_out_weight = lambda i: blocks[i].attn.proj.weight
            get_attn_out_bias = lambda i: blocks[i].attn.proj.bias
            get_mlp_in_weight = lambda i: blocks[i].mlp.fc1.weight
            get_mlp_in_bias = lambda i: blocks[i].mlp.fc1.bias
            get_mlp_out_weight = lambda i: blocks[i].mlp.fc2.weight
            get_mlp_out_bias = lambda i: blocks[i].mlp.fc2.bias

            attn_in_dim = get_attn_in_bias(0).shape[0]
            attn_out_dim = get_attn_out_bias(0).shape[0]
            mlp_in_dim = get_mlp_in_bias(0).shape[0]
            mlp_out_dim = get_mlp_out_bias(0).shape[0]

        use_full_tuning = cfg.full_tuning
        use_bias_tuning = cfg.bias_tuning
        use_ln_tuning = cfg.ln_tuning
        use_vpt_shallow = cfg.vpt_shallow
        use_vpt_deep = cfg.vpt_deep
        use_adapter = cfg.adapter
        use_adaptformer = cfg.adaptformer
        use_lora = cfg.lora
        use_lora_mlp = cfg.lora_mlp
        use_ssf_attn = cfg.ssf_attn
        use_ssf_mlp = cfg.ssf_mlp
        use_ssf_ln = cfg.ssf_ln
        use_mask = cfg.mask
        partial = cfg.partial
        vpt_len = cfg.vpt_len
        adapter_dim = cfg.adapter_dim
        mask_ratio = cfg.mask_ratio
        mask_seed = cfg.mask_seed

        # 鏂板PEFT鏂规硶鍙傛暟
        # AdaLoRA specific configurations
        use_adalora = getattr(cfg, 'adalora', False)
        adalora_init_r = getattr(cfg, 'adalora_init_r', None)
        adalora_target_r = getattr(cfg, 'adalora_target_r', None)
        adalora_alpha = getattr(cfg, 'adalora_alpha', 8)
        adalora_dropout = getattr(cfg, 'adalora_dropout', 0.0)
        # VBLoRA specific configurations
        use_vblora = getattr(cfg, 'vblora', False)
        vblora_r = getattr(cfg, 'vblora_r', None)
        vblora_num_vectors = getattr(cfg, 'vblora_num_vectors', 256)
        vblora_vector_length = getattr(cfg, 'vblora_vector_length', 256)
        vblora_topk = getattr(cfg, 'vblora_topk', 2)
        vblora_dropout = getattr(cfg, 'vblora_dropout', 0.0)
        vblora_init_logits_std = getattr(cfg, 'vblora_init_logits_std', 0.1)
        vblora_init_vector_bank_bound = getattr(cfg, 'vblora_init_vector_bank_bound', 0.02)
        # VeRA specific configurations
        use_vera = getattr(cfg, 'vera', False)
        vera_r = getattr(cfg, 'vera_r', None)
        vera_projection_seed = getattr(cfg, 'vera_projection_seed', 0)
        vera_d_initial = getattr(cfg, 'vera_d_initial', 0.1)
        vera_save_projection = getattr(cfg, 'vera_save_projection', True)
        vera_dropout = getattr(cfg, 'vera_dropout', 0.0)
        # ABBA-Adapter specific configurations
        use_abba = getattr(cfg, 'abba', False)
        abba_r1 = getattr(cfg, 'abba_r1', 8)
        abba_r2 = getattr(cfg, 'abba_r2', 8)
        abba_alpha1 = getattr(cfg, 'abba_alpha1', 8)
        abba_alpha2 = getattr(cfg, 'abba_alpha2', 8)
        abba_dropout = getattr(cfg, 'abba_dropout', 0.0)
        # FourierFT specific configurations
        use_fourierft = getattr(cfg, 'fourierft', False)
        fourierft_n_frequency = int(getattr(cfg, 'fourierft_n_frequency', 1000))
        fourierft_scaling = float(getattr(cfg, 'fourierft_scaling', 150.0))
        fourierft_random_loc_seed = int(getattr(cfg, 'fourierft_random_loc_seed', 777))
        fourierft_init_weights = bool(getattr(cfg, 'fourierft_init_weights', False))
        # UniLoRA specific configurations
        use_unilora = getattr(cfg, 'unilora', False)
        unilora_theta_d_length = int(getattr(cfg, 'unilora_theta_d_length', 256))
        unilora_proj_seed = int(getattr(cfg, 'unilora_proj_seed', 42))
        unilora_init_bound = float(getattr(cfg, 'unilora_init_bound', 0.02))



        if partial is None:
            _start, _end = 0, n_layers
        elif isinstance(partial, int):
            _start, _end = n_layers - partial, n_layers
        elif isinstance(partial, list):
            _start, _end = partial[0], partial[1]

        if selected_layers is None:
            self.selected_layers = list(range(_start, _end))
        else:
            self.selected_layers = sorted({i for i in selected_layers if 0 <= i < n_layers})
        _selected_layers_set = set(self.selected_layers)
        
        if (use_vpt_shallow or use_vpt_deep) and (vpt_len is None):
            vpt_len = 10
            print("Visual prompt length set to {}".format(vpt_len))
        
        if (use_adapter or use_adaptformer or use_lora or use_lora_mlp or use_vblora or use_vera or use_unilora) and (adapter_dim is None):
            adapter_dim = 2 ** max(0, int(math.log2(num_classes / (n_layers * 2))))
            # adapter_dim = max(1, num_classes // (n_layers * 2))
            print("Adapter bottle dimension set to {}".format(adapter_dim))
        
        if use_vblora and vblora_r is None:
            vblora_r = adapter_dim if adapter_dim is not None else 4
            print("VBLoRA rank set to {}".format(vblora_r))
        
        if use_vera and vera_r is None:
            vera_r = adapter_dim if adapter_dim is not None else 4
            print("VeRA rank set to {}".format(vera_r))
        
        if use_mask and mask_ratio is None:
            mask_ratio = num_classes / (12 * n_layers * emb_dim)
            mask_ratio = max(0.001, mask_ratio // 0.001 * 0.001)
            print("Mask ratio set to {}".format(mask_ratio))
        
        if use_mask and mask_seed is None:
            mask_seed = 0

        if use_full_tuning:
            block_tuned = blocks[_start: _end]
        else:
            block_tuned = None

        if use_bias_tuning:
            bias_tuned = nn.ParameterList([
                param for name, param in blocks.named_parameters()
                if name.endswith("bias")
            ])
        else:
            bias_tuned = None
        
        if use_ln_tuning:
            ln_tuned = nn.ModuleList([
                mod for name, mod in blocks.named_modules()
                if isinstance(mod, nn.LayerNorm)
            ])
        else:
            ln_tuned = None

        assert bool(use_vpt_shallow) + bool(use_vpt_deep) < 2
        if use_vpt_shallow:
            vpt_list = nn.ModuleList([
                VPT(vpt_len=vpt_len, seq_len=seq_len, patch_size=patch_size, emb_dim=emb_dim, dtype=dtype),
                *[None] * (n_layers - 1)
            ])
        elif use_vpt_deep:
            vpt_list = nn.ModuleList([None] * n_layers)
            for layer_idx in self.selected_layers:
                vpt_list[layer_idx] = VPT(vpt_len=vpt_len, seq_len=seq_len, patch_size=patch_size, emb_dim=emb_dim, dtype=dtype)
        else:
            vpt_list = nn.ModuleList([None] * n_layers)
        
        if use_adapter:
            adapter_list = nn.ModuleList([
                Adapter(in_dim=emb_dim, bottle_dim=adapter_dim, dtype=dtype) if i in _selected_layers_set else None
                for i in range(n_layers)
            ])
        else:
            adapter_list = nn.ModuleList([None] * n_layers)

        if use_adaptformer:
            adaptformer_list = nn.ModuleList([
                AdaptFormer(in_dim=emb_dim, bottle_dim=adapter_dim, dtype=dtype) if i in _selected_layers_set else None
                for i in range(n_layers)
            ])
        else:
            adaptformer_list = nn.ModuleList([None] * n_layers)

        if use_lora:
            lora_list = nn.ModuleList([
                nn.ModuleDict({
                    "q": LoRA(in_dim=emb_dim, bottle_dim=adapter_dim, dtype=dtype),
                    "v": LoRA(in_dim=emb_dim, bottle_dim=adapter_dim, dtype=dtype),
                }) if i in _selected_layers_set else None
                for i in range(n_layers)
            ])
        else:
            lora_list = nn.ModuleList([None] * n_layers)

        if use_lora_mlp:
            lora_mlp_list = nn.ModuleList([
                nn.ModuleDict({
                    "1": LoRA(in_dim=emb_dim, bottle_dim=adapter_dim, out_dim=mlp_in_dim, dtype=dtype),
                    "2": LoRA(in_dim=mlp_in_dim, bottle_dim=adapter_dim, out_dim=emb_dim, dtype=dtype),
                }) if i in _selected_layers_set else None
                for i in range(n_layers)
            ])
        else:
            lora_mlp_list = nn.ModuleList([None] * n_layers)

        if use_ssf_attn:
            ssf_attn_list = nn.ModuleList([
                nn.ModuleDict({
                    "attn_in": SSF(attn_in_dim, dtype=dtype),
                    "attn_out": SSF(attn_out_dim, dtype=dtype),
                }) if i in _selected_layers_set else None
                for i in range(n_layers)
            ])
        else:
            ssf_attn_list = nn.ModuleList([None] * n_layers)

        if use_ssf_mlp:
            ssf_mlp_list = nn.ModuleList([
                nn.ModuleDict({
                    "mlp_in": SSF(mlp_in_dim, dtype=dtype),
                    "mlp_out": SSF(mlp_out_dim, dtype=dtype),
                }) if i in _selected_layers_set else None
                for i in range(n_layers)
            ])
        else:
            ssf_mlp_list = nn.ModuleList([None] * n_layers)
        
        if use_ssf_ln:
            ssf_ln_list = nn.ModuleList([
                nn.ModuleDict({
                    "ln_1": SSF(emb_dim, dtype=dtype),
                    "ln_2": SSF(emb_dim, dtype=dtype),
                }) if i in _selected_layers_set else None
                for i in range(n_layers)
            ])
        else:
            ssf_ln_list = nn.ModuleList([None] * n_layers)

        if use_mask:
            generator = torch.Generator().manual_seed(mask_seed)
            masked_linear_list = nn.ModuleList([
                nn.ModuleDict({
                    "attn_in": MaskedLinear(weight=get_attn_in_weight(i), bias=get_attn_in_bias(i),
                                            ratio=mask_ratio, generator=generator),
                    "attn_out": MaskedLinear(weight=get_attn_out_weight(i), bias=get_attn_out_bias(i),
                                             ratio=mask_ratio, generator=generator),
                    "mlp_in": MaskedLinear(weight=get_mlp_in_weight(i), bias=get_mlp_in_bias(i),
                                           ratio=mask_ratio, generator=generator),
                    "mlp_out": MaskedLinear(weight=get_mlp_out_weight(i), bias=get_mlp_out_bias(i),
                                            ratio=mask_ratio, generator=generator),
                }) if i in _selected_layers_set else None
                for i in range(n_layers)
            ])
        else:
            masked_linear_list = nn.ModuleList([None] * n_layers)

        # 新增 PEFT 方法
        # AdaLoRA: Adaptive Low-Rank Adaptation
        if use_adalora:
            # 初始化 AdaLoRA 层
            adalora_list = nn.ModuleList([None] * n_layers)
            adalora_mlp_list = nn.ModuleList([None] * n_layers)
            
            for layer_idx in self.selected_layers:
                # 注意力分支上的 AdaLoRA（q/v）
                layer_modules = {}
                for key in ["q", "v"]:
                    layer_modules[key] = AdaLoRA(
                        in_dim=emb_dim,
                        out_dim=emb_dim,
                        init_r=adalora_init_r,
                        target_r=adalora_target_r,
                        alpha=adalora_alpha,
                        dropout=adalora_dropout,
                        dtype=dtype
                    )
                adalora_list[layer_idx] = nn.ModuleDict(layer_modules)
                
                # MLP 分支上的 AdaLoRA
                if cfg.lora_mlp:
                    mlp_modules = {}
                    mlp_modules["1"] = AdaLoRA(
                        in_dim=emb_dim,
                        out_dim=mlp_in_dim,
                        init_r=adalora_init_r,
                        target_r=adalora_target_r,
                        alpha=adalora_alpha,
                        dropout=adalora_dropout,
                        dtype=dtype
                    )
                    mlp_modules["2"] = AdaLoRA(
                        in_dim=mlp_in_dim,
                        out_dim=emb_dim,
                        init_r=adalora_init_r,
                        target_r=adalora_target_r,
                        alpha=adalora_alpha,
                        dropout=adalora_dropout,
                        dtype=dtype
                    )
                    adalora_mlp_list[layer_idx] = nn.ModuleDict(mlp_modules)
                else:
                    adalora_mlp_list[layer_idx] = None
        else:
            adalora_list = nn.ModuleList([None] * n_layers)
            adalora_mlp_list = nn.ModuleList([None] * n_layers)

        # VBLoRA: Vector-Based LoRA
        if use_vblora:
            # 初始化共享向量库
            # 形状: (num_vectors, vector_length)
            vblora_vector_bank = nn.Parameter(
                torch.empty(vblora_num_vectors, vblora_vector_length, dtype=dtype)
            )
            # 使用均匀分布初始化，范围 [-bound, bound]
            nn.init.uniform_(vblora_vector_bank, -vblora_init_vector_bank_bound, vblora_init_vector_bank_bound)
            self.vblora_vector_bank = vblora_vector_bank
            
            # 初始化 VBLoRA 层（仅在 selected_layers 上生效）
            vblora_list = nn.ModuleList([None] * n_layers)
            vblora_mlp_list = nn.ModuleList([None] * n_layers)
            
            for layer_idx in self.selected_layers:
                # 注意力分支上的 VBLoRA（q/v）
                layer_modules = {}
                for key in ["q", "v"]:
                    layer_modules[key] = VBLoRA(
                        in_dim=emb_dim,
                        out_dim=emb_dim,
                        r=vblora_r,
                        num_vectors=vblora_num_vectors,
                        vector_length=vblora_vector_length,
                        topk=vblora_topk,
                        vblora_dropout=vblora_dropout,
                        vblora_vector_bank=self.vblora_vector_bank,
                        init_logits_std=vblora_init_logits_std,
                        dtype=dtype
                    )
                vblora_list[layer_idx] = nn.ModuleDict(layer_modules)
                
                # MLP 分支上的 VBLoRA
                if cfg.lora_mlp:
                    mlp_modules = {}
                    mlp_modules["1"] = VBLoRA(
                        in_dim=emb_dim,
                        out_dim=mlp_in_dim,
                        r=vblora_r,
                        num_vectors=vblora_num_vectors,
                        vector_length=vblora_vector_length,
                        topk=vblora_topk,
                        vblora_dropout=vblora_dropout,
                        vblora_vector_bank=self.vblora_vector_bank,
                        init_logits_std=vblora_init_logits_std,
                        dtype=dtype
                    )
                    mlp_modules["2"] = VBLoRA(
                        in_dim=mlp_in_dim,
                        out_dim=emb_dim,
                        r=vblora_r,
                        num_vectors=vblora_num_vectors,
                        vector_length=vblora_vector_length,
                        topk=vblora_topk,
                        vblora_dropout=vblora_dropout,
                        vblora_vector_bank=self.vblora_vector_bank,
                        init_logits_std=vblora_init_logits_std,
                        dtype=dtype
                    )
                    vblora_mlp_list[layer_idx] = nn.ModuleDict(mlp_modules)
                else:
                    vblora_mlp_list[layer_idx] = None
        else:
            vblora_list = nn.ModuleList([None] * n_layers)
            vblora_mlp_list = nn.ModuleList([None] * n_layers)
            self.vblora_vector_bank = None

        # VeRA: Vector-based Random Matrix Adaptation
        if use_vera:
            # 初始化共享随机投影矩阵 A/B
            # 使用 Kaiming 初始化
            generator = torch.Generator(device="cpu").manual_seed(vera_projection_seed)
            
            # 计算共享矩阵需要覆盖的最大输入/输出维度
            max_in_dim = emb_dim
            max_out_dim = emb_dim
            
            # 若启用 MLP 分支，扩大维度上限
            if cfg.lora_mlp:
                max_in_dim = max(max_in_dim, mlp_in_dim)
                max_out_dim = max(max_out_dim, mlp_in_dim)
            
            # 初始化 vera_A 与 vera_B
            vera_A = torch.empty(vera_r, max_in_dim, dtype=dtype)
            vera_B = torch.empty(max_out_dim, vera_r, dtype=dtype)
            
            # Kaiming 均匀初始化
            fan = max_in_dim
            gain = math.sqrt(2)
            std = gain / math.sqrt(fan)
            bound = math.sqrt(3.0) * std
            with torch.no_grad():
                vera_A.uniform_(-bound, bound)
            
            fan = vera_r
            std = gain / math.sqrt(fan)
            bound = math.sqrt(3.0) * std
            with torch.no_grad():
                vera_B.uniform_(-bound, bound)
            
            # 注册为 buffer（不参与训练）
            self.register_buffer('vera_A', vera_A, persistent=vera_save_projection)
            self.register_buffer('vera_B', vera_B, persistent=vera_save_projection)
            
            vera_list = nn.ModuleList([None] * n_layers)
            vera_mlp_list = nn.ModuleList([None] * n_layers)
            
            for layer_idx in self.selected_layers:
                layer_modules = {}
                for key in ["q", "v"]:
                    layer_modules[key] = VeRA(
                        in_dim=emb_dim,
                        out_dim=emb_dim,
                        r=vera_r,
                        vera_A=self.vera_A,
                        vera_B=self.vera_B,
                        d_initial=vera_d_initial,
                        vera_dropout=vera_dropout,
                        dtype=dtype
                    )
                vera_list[layer_idx] = nn.ModuleDict(layer_modules)
                
                if cfg.lora_mlp:
                    mlp_modules = {}
                    mlp_modules["1"] = VeRA(
                        in_dim=emb_dim,
                        out_dim=mlp_in_dim,
                        r=vera_r,
                        vera_A=self.vera_A,
                        vera_B=self.vera_B,
                        d_initial=vera_d_initial,
                        vera_dropout=vera_dropout,
                        dtype=dtype
                    )
                    mlp_modules["2"] = VeRA(
                        in_dim=mlp_in_dim,
                        out_dim=emb_dim,
                        r=vera_r,
                        vera_A=self.vera_A,
                        vera_B=self.vera_B,
                        d_initial=vera_d_initial,
                        vera_dropout=vera_dropout,
                        dtype=dtype
                    )
                    vera_mlp_list[layer_idx] = nn.ModuleDict(mlp_modules)
                else:
                    vera_mlp_list[layer_idx] = None
        else:
            vera_list = nn.ModuleList([None] * n_layers)
            vera_mlp_list = nn.ModuleList([None] * n_layers)
            self.vera_A = None
            self.vera_B = None
        # ABBA-Adapter: Adapter with Binary Block Attention
        if use_abba:
            abba_list = nn.ModuleList([None] * n_layers)
            abba_mlp_list = nn.ModuleList([None] * n_layers)

            for layer_idx in self.selected_layers:
                layer_modules = {}
                attn_in_weight = get_attn_in_weight(layer_idx)
                q_base_weight = attn_in_weight[:emb_dim, :]
                v_base_weight = attn_in_weight[2 * emb_dim:3 * emb_dim, :]
                for key in ["q", "v"]:
                    layer_modules[key] = ABBA(
                        in_dim=emb_dim,
                        out_dim=emb_dim,
                        r1=abba_r1,
                        r2=abba_r2,
                        alpha1=abba_alpha1,
                        alpha2=abba_alpha2,
                        dropout=abba_dropout,
                        init_weight=q_base_weight if key == "q" else v_base_weight,
                        dtype=dtype
                    )
                abba_list[layer_idx] = nn.ModuleDict(layer_modules)

                if cfg.lora_mlp:
                    mlp_modules = {}
                    mlp_modules["1"] = ABBA(
                        in_dim=emb_dim,
                        out_dim=mlp_in_dim,
                        r1=abba_r1,
                        r2=abba_r2,
                        alpha1=abba_alpha1,
                        alpha2=abba_alpha2,
                        dropout=abba_dropout,
                        init_weight=get_mlp_in_weight(layer_idx),
                        dtype=dtype
                    )
                    mlp_modules["2"] = ABBA(
                        in_dim=mlp_in_dim,
                        out_dim=emb_dim,
                        r1=abba_r1,
                        r2=abba_r2,
                        alpha1=abba_alpha1,
                        alpha2=abba_alpha2,
                        dropout=abba_dropout,
                        init_weight=get_mlp_out_weight(layer_idx),
                        dtype=dtype
                    )
                    abba_mlp_list[layer_idx] = nn.ModuleDict(mlp_modules)
                else:
                    abba_mlp_list[layer_idx] = None
        else:
            abba_list = nn.ModuleList([None] * n_layers)
            abba_mlp_list = nn.ModuleList([None] * n_layers)

        # FourierFT: sparse learnable spectrum -> ifft2 -> dense delta weight
        if use_fourierft:
            fourierft_list = nn.ModuleList([None] * n_layers)
            fourierft_mlp_list = nn.ModuleList([None] * n_layers)

            for layer_idx in self.selected_layers:
                layer_modules = {}
                for key in ["q", "v"]:
                    layer_modules[key] = FourierFT(
                        in_dim=emb_dim,
                        out_dim=emb_dim,
                        n_frequency=fourierft_n_frequency,
                        scaling=fourierft_scaling,
                        random_loc_seed=fourierft_random_loc_seed + layer_idx,
                        init_weights=fourierft_init_weights,
                        dtype=dtype,
                    )
                fourierft_list[layer_idx] = nn.ModuleDict(layer_modules)

                if cfg.lora_mlp:
                    mlp_modules = {}
                    mlp_modules["1"] = FourierFT(
                        in_dim=emb_dim,
                        out_dim=mlp_in_dim,
                        n_frequency=fourierft_n_frequency,
                        scaling=fourierft_scaling,
                        random_loc_seed=fourierft_random_loc_seed + layer_idx * 2 + 1,
                        init_weights=fourierft_init_weights,
                        dtype=dtype,
                    )
                    mlp_modules["2"] = FourierFT(
                        in_dim=mlp_in_dim,
                        out_dim=emb_dim,
                        n_frequency=fourierft_n_frequency,
                        scaling=fourierft_scaling,
                        random_loc_seed=fourierft_random_loc_seed + layer_idx * 2 + 2,
                        init_weights=fourierft_init_weights,
                        dtype=dtype,
                    )
                    fourierft_mlp_list[layer_idx] = nn.ModuleDict(mlp_modules)
                else:
                    fourierft_mlp_list[layer_idx] = None
        else:
            fourierft_list = nn.ModuleList([None] * n_layers)
            fourierft_mlp_list = nn.ModuleList([None] * n_layers)

        # UniLoRA: 先统计总索引数量，再生成全局均匀索引
        # 原理：使用共享向量库 theta_d，通过全局均匀映射复用参数
        if use_unilora:
            # 若使用 Aletheia，仅对 selected_layers 计算索引
            num_layers_unilora = len(self.selected_layers)
            
            # 计算 UniLoRA 所需总索引数
            # 每层包含 q/v 两个分支，每个分支有 A/B 两个矩阵
            # LIFT 中 LoRA 的形式:
            #   x @ A @ B，其中 A: (in_dim, bottle_dim), B: (bottle_dim, in_dim)
            # 对应索引形状:
            #   indices_A: (emb_dim, adapter_dim)
            #   indices_B: (adapter_dim, emb_dim)
            # 注意力分支索引数（q + v）
            attn_indices_per_layer = emb_dim * adapter_dim + adapter_dim * emb_dim  # A + B
            total_indices = num_layers_unilora * 2 * attn_indices_per_layer  # 2 for q and v
            
            # 若启用 MLP 分支的 UniLoRA
            if cfg.lora_mlp:
                # MLP 输入/输出分支的索引数
                mlp_in_indices_per_layer = emb_dim * adapter_dim + adapter_dim * mlp_in_dim  # A: (emb_dim, adapter_dim), B: (adapter_dim, mlp_in_dim)
                mlp_out_indices_per_layer = mlp_in_dim * adapter_dim + adapter_dim * emb_dim  # A: (mlp_in_dim, adapter_dim), B: (adapter_dim, emb_dim)
                total_indices += num_layers_unilora * (mlp_in_indices_per_layer + mlp_out_indices_per_layer)
            
            # 生成全局均匀分布索引
            all_indices = generate_unilora_indices(total_indices, unilora_theta_d_length, unilora_proj_seed)
            
            # 初始化共享向量库 theta_d
            unilora_theta_d = nn.Parameter(torch.empty(unilora_theta_d_length, dtype=dtype))
            nn.init.uniform_(unilora_theta_d, -unilora_init_bound, unilora_init_bound)
            
            # 统计每个索引被使用的频次，用于归一化
            counts = torch.bincount(all_indices, minlength=unilora_theta_d_length)
            sqrt_counts = 1.0 / torch.sqrt(counts.float())
            
            # 分配索引到每一层
            pointer = 0
            unilora_list = nn.ModuleList([None] * n_layers)
            unilora_mlp_list = nn.ModuleList([None] * n_layers)
            
            for layer_idx in self.selected_layers:
                # 注意力分支 UniLoRA
                layer_modules = {}
                for key in ["q", "v"]:
                    # A 矩阵索引: (emb_dim, adapter_dim)
                    num_A = emb_dim * adapter_dim
                    indices_A = all_indices[pointer:pointer + num_A].view(emb_dim, adapter_dim).clone()
                    scales_A = sqrt_counts[indices_A.long()]
                    pointer += num_A
                    
                    # B 矩阵索引: (adapter_dim, emb_dim)
                    num_B = adapter_dim * emb_dim
                    indices_B = all_indices[pointer:pointer + num_B].view(adapter_dim, emb_dim).clone()
                    scales_B = sqrt_counts[indices_B.long()]
                    pointer += num_B
                    
                    layer_modules[key] = UniLoRA(
                        in_dim=emb_dim, 
                        bottle_dim=adapter_dim,
                        theta_d=unilora_theta_d,
                        indices_A=indices_A,
                        indices_B=indices_B,
                        scales_A=scales_A,
                        scales_B=scales_B,
                        dtype=dtype
                    )
                unilora_list[layer_idx] = nn.ModuleDict(layer_modules)
                
                # MLP 分支 UniLoRA
                if cfg.lora_mlp:
                    mlp_modules = {}
                    # MLP 输入层
                    # A: (emb_dim, adapter_dim), B: (adapter_dim, mlp_in_dim)
                    num_A = emb_dim * adapter_dim
                    indices_A = all_indices[pointer:pointer + num_A].view(emb_dim, adapter_dim).clone()
                    scales_A = sqrt_counts[indices_A.long()]
                    pointer += num_A
                    
                    num_B = adapter_dim * mlp_in_dim
                    indices_B = all_indices[pointer:pointer + num_B].view(adapter_dim, mlp_in_dim).clone()
                    scales_B = sqrt_counts[indices_B.long()]
                    pointer += num_B
                    
                    mlp_modules["1"] = UniLoRA(
                        in_dim=emb_dim, 
                        bottle_dim=adapter_dim,
                        theta_d=unilora_theta_d,
                        indices_A=indices_A,
                        indices_B=indices_B,
                        scales_A=scales_A,
                        scales_B=scales_B,
                        dtype=dtype
                    )
                    
                    # MLP 输出层
                    # A: (mlp_in_dim, adapter_dim), B: (adapter_dim, emb_dim)
                    num_A = mlp_in_dim * adapter_dim
                    indices_A = all_indices[pointer:pointer + num_A].view(mlp_in_dim, adapter_dim).clone()
                    scales_A = sqrt_counts[indices_A.long()]
                    pointer += num_A
                    
                    num_B = adapter_dim * emb_dim
                    indices_B = all_indices[pointer:pointer + num_B].view(adapter_dim, emb_dim).clone()
                    scales_B = sqrt_counts[indices_B.long()]
                    pointer += num_B
                    
                    mlp_modules["2"] = UniLoRA(
                        in_dim=mlp_in_dim, 
                        bottle_dim=adapter_dim,
                        theta_d=unilora_theta_d,
                        indices_A=indices_A,
                        indices_B=indices_B,
                        scales_A=scales_A,
                        scales_B=scales_B,
                        dtype=dtype
                    )
                    unilora_mlp_list[layer_idx] = nn.ModuleDict(mlp_modules)
                else:
                    unilora_mlp_list[layer_idx] = None
            
            # 保存共享向量库引用
            self.unilora_theta_d = unilora_theta_d
        else:
            unilora_list = nn.ModuleList([None] * n_layers)
            unilora_mlp_list = nn.ModuleList([None] * n_layers)
            self.unilora_theta_d = None



        # To be optimized
        self.block_tuned = block_tuned
        self.bias_tuned = bias_tuned
        self.ln_tuned = ln_tuned
        self.vpt_list = vpt_list
        self.adapter_list = adapter_list
        self.adaptformer_list = adaptformer_list
        self.lora_list = lora_list
        self.lora_mlp_list = lora_mlp_list
        self.ssf_attn_list = ssf_attn_list
        self.ssf_mlp_list = ssf_mlp_list
        self.ssf_ln_list = ssf_ln_list
        self.masked_linear_list = masked_linear_list
        self.adalora_list = adalora_list
        self.adalora_mlp_list = adalora_mlp_list
        self.vblora_list = vblora_list
        self.vblora_mlp_list = vblora_mlp_list
        self.vera_list = vera_list
        self.vera_mlp_list = vera_mlp_list
        self.abba_list = abba_list
        self.abba_mlp_list = abba_mlp_list
        self.fourierft_list = fourierft_list
        self.fourierft_mlp_list = fourierft_mlp_list
        self.unilora_list = unilora_list
        self.unilora_mlp_list = unilora_mlp_list


class Peft_ViT(nn.Module):
    def __init__(self, vit_model, cfg=None):
        super().__init__()

        if isinstance(vit_model, CLIP_ViT):
            self.backbone = "CLIP-VIT"
            self.patch_embedding = vit_model.conv1
            self.class_embedding = vit_model.class_embedding
            self.positional_embedding = vit_model.positional_embedding
            self.ln_pre = vit_model.ln_pre
            self.blocks = vit_model.transformer.resblocks
            self.ln_post = vit_model.ln_post
            self.proj = vit_model.proj  # not used
            self.out_dim = self.ln_post.bias.shape[0]
            # self.out_dim = self.proj.shape[1]
        
        elif isinstance(vit_model, ViT):
            self.backbone = "ViT"
            self.patch_embedding = vit_model.patch_embed.proj
            self.class_embedding = vit_model.cls_token
            self.positional_embedding = vit_model.pos_embed
            self.ln_pre = vit_model.norm_pre
            self.blocks = vit_model.blocks
            self.ln_post = vit_model.norm
            self.proj = nn.Identity()
            self.out_dim = self.ln_post.bias.shape[0]

        self.use_qlora = False
        self.qlora_quant_type = "nf4"
        self.qlora_double_quant = True
        self.qlora_compute_dtype = None
        self._qlora_cache = {}

        if cfg is not None and getattr(cfg, "qlora", False):
            if bnb is None:
                raise ImportError("QLoRA requires bitsandbytes, but it is not installed.")
            if int(getattr(cfg, "qlora_bits", 4)) != 4:
                raise ValueError("Current LIFT QLoRA integration only supports qlora_bits=4.")
            if getattr(cfg, "mask", False):
                raise ValueError("mask tuning is incompatible with QLoRA (frozen quantized backbone).")
            if getattr(cfg, "full_tuning", False) or getattr(cfg, "bias_tuning", False) or getattr(cfg, "ln_tuning", False):
                raise ValueError("full/bias/ln tuning is incompatible with QLoRA (frozen quantized backbone).")

            self.use_qlora = True
            self.qlora_quant_type = str(getattr(cfg, "qlora_quant_type", "nf4")).lower()
            if self.qlora_quant_type not in ["nf4", "fp4"]:
                raise ValueError("qlora_quant_type must be one of ['nf4', 'fp4'].")
            self.qlora_double_quant = bool(getattr(cfg, "qlora_double_quant", True))
            self.qlora_compute_dtype = self._resolve_compute_dtype(getattr(cfg, "qlora_compute_dtype", "fp16"))

    @staticmethod
    def _resolve_compute_dtype(dtype_name):
        mapping = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }
        key = str(dtype_name).lower()
        if key not in mapping:
            raise ValueError("qlora_compute_dtype must be one of ['fp16', 'bf16', 'fp32'].")
        return mapping[key]

    def _qlora_linear(self, x, weight, bias, cache_key):
        if (not self.use_qlora) or weight.requires_grad:
            return F.linear(x, weight, bias)

        cache = self._qlora_cache.get(cache_key, None)
        current_shape = tuple(weight.shape)
        if (
            cache is None
            or cache["shape"] != current_shape
            or cache["device"] != weight.device
            or cache["dtype"] != weight.dtype
        ):
            w = weight.detach().to(self.qlora_compute_dtype)
            qweight, qstate = bnb.functional.quantize_4bit(
                w,
                quant_type=self.qlora_quant_type,
                compress_statistics=self.qlora_double_quant,
            )
            cache = {
                "qweight_t": qweight.t().contiguous(),
                "qstate": qstate,
                "shape": current_shape,
                "device": weight.device,
                "dtype": weight.dtype,
            }
            self._qlora_cache[cache_key] = cache

        x_q = x.to(self.qlora_compute_dtype)
        bias_q = bias.to(self.qlora_compute_dtype) if bias is not None else None
        try:
            out = bnb.matmul_4bit(x_q, cache["qweight_t"], quant_state=cache["qstate"], bias=bias_q)
        except RuntimeError as err:
            if "must have the same dtype" not in str(err):
                raise
            w_deq = bnb.functional.dequantize_4bit(cache["qweight_t"], quant_state=cache["qstate"])
            x_q = x_q.to(w_deq.dtype)
            bias_q = bias_q.to(w_deq.dtype) if bias_q is not None else None
            out = F.linear(x_q, w_deq.t(), bias_q)
        return out.to(x.dtype)

    @property
    def dtype(self):
        return self.patch_embedding.weight.dtype

    def forward(self, x, tuner=None, head=None):
        x = x.to(self.dtype)
        x = self.patch_embedding(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x = torch.cat([self.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1), x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)

        _bsz = x.shape[0]
        _seq_len = x.shape[1]
        _emb_dim = x.shape[2]

        n_layers = len(self.blocks)

        for i in range(n_layers):
            block = self.blocks[i]

            if tuner is not None:
                vpt = tuner.vpt_list[i]
                adapter = tuner.adapter_list[i]
                adaptformer = tuner.adaptformer_list[i]
                lora = tuner.lora_list[i]
                lora_mlp = tuner.lora_mlp_list[i]
                adalora = tuner.adalora_list[i]
                adalora_mlp = tuner.adalora_mlp_list[i]
                vblora = tuner.vblora_list[i]
                vblora_mlp = tuner.vblora_mlp_list[i]
                vera = tuner.vera_list[i]
                vera_mlp = tuner.vera_mlp_list[i]
                abba = tuner.abba_list[i]
                abba_mlp = tuner.abba_mlp_list[i]
                fourierft = tuner.fourierft_list[i]
                fourierft_mlp = tuner.fourierft_mlp_list[i]
                unilora = tuner.unilora_list[i]
                unilora_mlp = tuner.unilora_mlp_list[i]
                ssf_attn = tuner.ssf_attn_list[i]
                ssf_mlp = tuner.ssf_mlp_list[i]
                ssf_ln = tuner.ssf_ln_list[i]
                masked_linear = tuner.masked_linear_list[i]
            else:
                vpt = adapter = adaptformer = lora = lora_mlp = adalora = adalora_mlp = vblora = vblora_mlp = vera = vera_mlp = abba = abba_mlp = fourierft = fourierft_mlp = unilora = unilora_mlp = ssf_attn = ssf_mlp = ssf_ln = masked_linear = None

            if vpt is not None:
                x = vpt(x)

            _seq_len_after_vpt = x.shape[1]

            x = x.permute(1, 0, 2)  # NLD -> LND

            if self.backbone == "CLIP-VIT":
                _attn = block.attn
                _ln_1 = block.ln_1
                _mlp = block.mlp
                _ln_2 = block.ln_2

                _attn_in_proj_weight = _attn.in_proj_weight
                _attn_in_proj_bias = _attn.in_proj_bias
                _attn_out_proj_weight = _attn.out_proj.weight
                _attn_out_proj_bias = _attn.out_proj.bias
                _mlp_in_proj_weight = _mlp[0].weight
                _mlp_in_proj_bias = _mlp[0].bias
                _mlp_act = _mlp[1]
                _mlp_out_proj_weight = _mlp[2].weight
                _mlp_out_proj_bias = _mlp[2].bias

                _num_heads = _attn.num_heads
                _head_dim = _emb_dim // _num_heads
            
            elif self.backbone == "ViT":
                _attn = block.attn
                _ln_1 = block.norm1
                _mlp = block.mlp
                _ln_2 = block.norm2

                _attn_in_proj_weight = _attn.qkv.weight
                _attn_in_proj_bias = _attn.qkv.bias
                _attn_out_proj_weight = _attn.proj.weight
                _attn_out_proj_bias = _attn.proj.bias
                _mlp_in_proj_weight = _mlp.fc1.weight
                _mlp_in_proj_bias = _mlp.fc1.bias
                _mlp_act = _mlp.act
                _mlp_out_proj_weight = _mlp.fc2.weight
                _mlp_out_proj_bias = _mlp.fc2.bias

                _num_heads = _attn.num_heads
                _head_dim = _emb_dim // _num_heads

            ###############################
            ## Multi-Head Self-Attention ##
            ###############################
            identity = x  # deep copy

            x = _ln_1(x)
            if ssf_ln is not None:
                x = ssf_ln["ln_1"](x)

            if masked_linear is not None:
                qkv = masked_linear["attn_in"](x, _attn_in_proj_weight, _attn_in_proj_bias)
            else:
                if self.use_qlora:
                    qkv = self._qlora_linear(x, _attn_in_proj_weight, _attn_in_proj_bias, f"{i}.attn_in")
                else:
                    qkv = F.linear(x, _attn_in_proj_weight, _attn_in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)

            if lora is not None:
                q = q + lora["q"](x)
                v = v + lora["v"](x)
            if adalora is not None:
                q = q + adalora["q"](x)
                v = v + adalora["v"](x)
            if vblora is not None:
                q = q + vblora["q"](x)
                v = v + vblora["v"](x)
            if vera is not None:
                q = q + vera["q"](x)
                v = v + vera["v"](x)
            if abba is not None:
                q = q + abba["q"](x)
                v = v + abba["v"](x)
            if fourierft is not None:
                q = q + fourierft["q"](x)
                v = v + fourierft["v"](x)
            if unilora is not None:
                q = q + unilora["q"](x)
                v = v + unilora["v"](x)
            
            if ssf_attn is not None:
                qkv = torch.cat([q, k, v], dim=-1)
                qkv = ssf_attn["attn_in"](qkv)
                q, k, v = qkv.chunk(3, dim=-1)

            q = q.contiguous().view(q.shape[0], q.shape[1] * _num_heads, _head_dim).transpose(0, 1)
            k = k.contiguous().view(k.shape[0], k.shape[1] * _num_heads, _head_dim).transpose(0, 1)
            v = v.contiguous().view(v.shape[0], v.shape[1] * _num_heads, _head_dim).transpose(0, 1)
            
            x = F.scaled_dot_product_attention(q, k, v)
            # scaled_dot_product_attention:
            # q = q / math.sqrt(_head_dim)
            # attn = torch.bmm(q, k.transpose(-2, -1))
            # attn = F.softmax(attn, dim=-1)
            # x = torch.bmm(attn, v)

            x = x.transpose(0, 1).contiguous().view(-1, _emb_dim)
            
            if masked_linear is not None:
                x = masked_linear["attn_out"](x, _attn_out_proj_weight, _attn_out_proj_bias)
            else:
                if self.use_qlora:
                    x = self._qlora_linear(x, _attn_out_proj_weight, _attn_out_proj_bias, f"{i}.attn_out")
                else:
                    x = F.linear(x, _attn_out_proj_weight, _attn_out_proj_bias)
            if ssf_attn is not None:
                x = ssf_attn["attn_out"](x)

            x = x.view(_seq_len_after_vpt, _bsz, _emb_dim)

            x = x + identity

            ##########################
            ## Feed-Forward Network ##
            ##########################
            identity = x  # deep copy

            x = _ln_2(x)
            if ssf_ln is not None:
                x = ssf_ln["ln_2"](x)

            if masked_linear is not None:
                x_out = masked_linear["mlp_in"](x, _mlp_in_proj_weight, _mlp_in_proj_bias)
            else:
                if self.use_qlora:
                    x_out = self._qlora_linear(x, _mlp_in_proj_weight, _mlp_in_proj_bias, f"{i}.mlp_in")
                else:
                    x_out = F.linear(x, _mlp_in_proj_weight, _mlp_in_proj_bias)
            
            if lora_mlp is not None:
                x_out = x_out + lora_mlp["1"](x)
            if adalora_mlp is not None:
                x_out = x_out + adalora_mlp["1"](x)
            if vblora_mlp is not None:
                x_out = x_out + vblora_mlp["1"](x)
            if vera_mlp is not None:
                x_out = x_out + vera_mlp["1"](x)
            if abba_mlp is not None:
                x_out = x_out + abba_mlp["1"](x)
            if fourierft_mlp is not None:
                x_out = x_out + fourierft_mlp["1"](x)
            if unilora_mlp is not None:
                x_out = x_out + unilora_mlp["1"](x)
            
            x = x_out

            if ssf_mlp is not None:
                x = ssf_mlp["mlp_in"](x)
            
            x = _mlp_act(x)

            if masked_linear is not None:
                x_out = masked_linear["mlp_out"](x, _mlp_out_proj_weight, _mlp_out_proj_bias)
            else:
                if self.use_qlora:
                    x_out = self._qlora_linear(x, _mlp_out_proj_weight, _mlp_out_proj_bias, f"{i}.mlp_out")
                else:
                    x_out = F.linear(x, _mlp_out_proj_weight, _mlp_out_proj_bias)
            
            if lora_mlp is not None:
                x_out = x_out + lora_mlp["2"](x)
            if adalora_mlp is not None:
                x_out = x_out + adalora_mlp["2"](x)
            if vblora_mlp is not None:
                x_out = x_out + vblora_mlp["2"](x)
            if vera_mlp is not None:
                x_out = x_out + vera_mlp["2"](x)
            if abba_mlp is not None:
                x_out = x_out + abba_mlp["2"](x)
            if fourierft_mlp is not None:
                x_out = x_out + fourierft_mlp["2"](x)
            if unilora_mlp is not None:
                x_out = x_out + unilora_mlp["2"](x)
            
            x = x_out

            if ssf_mlp is not None:
                x = ssf_mlp["mlp_out"](x)
            
            if adapter is not None:
                x = x + adapter(x)
            
            if adaptformer is not None:
                x = x + adaptformer(identity)
            
            x = x + identity
            
            x = x.permute(1, 0, 2)  # LND -> NLD

        x = x[:, 0, :]
        x = self.ln_post(x)
        # x = x @ self.proj

        if head is None:
            return x
        else:
            return head(x)

