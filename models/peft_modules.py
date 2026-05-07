import math
from operator import mul
from functools import reduce

import torch
import torch.nn as nn
import torch.nn.functional as F


class VPT(nn.Module):
    def __init__(self, vpt_len, seq_len, patch_size, emb_dim, dtype=None):
        super().__init__()
        self.seq_len = seq_len
        self.prompt = nn.Parameter(torch.empty(vpt_len, emb_dim, dtype=dtype))
        init_val = math.sqrt(6. / float(3 * reduce(mul, patch_size, 1) + emb_dim))
        nn.init.uniform_(self.prompt, -init_val, init_val)
    
    @property
    def dtype(self):
        return self.prompt.dtype

    def forward(self, x):
        x = x[:, :self.seq_len, :]
        prompt = self.prompt.expand(x.shape[0], -1, -1)
        x = torch.cat([x, prompt], dim=1)
        return x


class Adapter(nn.Module):
    def __init__(self, in_dim, bottle_dim, dtype=None):
        super().__init__()
        self.ln = nn.LayerNorm(in_dim, dtype=dtype)
        self.down_proj = nn.Linear(in_dim, bottle_dim, dtype=dtype)
        self.relu = nn.ReLU(inplace=True)
        self.up_proj = nn.Linear(bottle_dim, in_dim, dtype=dtype)

        nn.init.kaiming_normal_(self.down_proj.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.zeros_(self.up_proj.bias)
    
    @property
    def dtype(self):
        return self.ln.weight.dtype
    
    def forward(self, x):
        x = self.ln(x)
        x = self.down_proj(x)
        x = self.relu(x)
        x = self.up_proj(x)
        return x


class AdaptFormer(nn.Module):
    def __init__(self, in_dim, bottle_dim, dtype=None):
        super().__init__()
        self.ln = nn.LayerNorm(in_dim, dtype=dtype)
        self.down_proj = nn.Linear(in_dim, bottle_dim, dtype=dtype)
        self.relu = nn.ReLU(inplace=True)
        self.up_proj = nn.Linear(bottle_dim, in_dim, dtype=dtype)
        self.scale = nn.Parameter(torch.ones(1, dtype=dtype))

        nn.init.kaiming_normal_(self.down_proj.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.zeros_(self.up_proj.bias)

    @property
    def dtype(self):
        return self.ln.weight.dtype

    def forward(self, x):
        x = self.ln(x)
        x = self.down_proj(x)
        x = self.relu(x)
        x = self.up_proj(x)
        x = x * self.scale
        return x


class LoRA(nn.Module):
    def __init__(self, in_dim, bottle_dim, out_dim=None, dtype=None):
        super().__init__()
        out_dim = in_dim if out_dim is None else out_dim
        self.lora_A = nn.Parameter(torch.zeros(in_dim, bottle_dim, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(bottle_dim, out_dim, dtype=dtype))
        self.scaling = 1.0 / bottle_dim
        
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @property
    def dtype(self):
        return self.lora_A.dtype

    def forward(self, x):
        x = x @ self.lora_A
        x = x @ self.lora_B
        x = self.scaling * x
        return x


class SSF(nn.Module):
    def __init__(self, in_dim, dtype=None):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(in_dim, dtype=dtype))
        self.shift = nn.Parameter(torch.zeros(in_dim, dtype=dtype))
        nn.init.normal_(self.scale, mean=1.0, std=0.02)
        nn.init.normal_(self.shift, std=0.02)

    @property
    def dtype(self):
        return self.scale.dtype

    def forward(self, x):
        if len(x.shape) == 4:  # for CNN
            return x * self.scale.view(1, -1, 1, 1) + self.shift.view(1, -1, 1, 1)
        else:
            return x * self.scale + self.shift

class MaskedLinear(nn.Module):
    def __init__(self, weight, bias, ratio=0.0, generator=None):
        super().__init__()
        # weight: (out_dim, in_dim)
        # bias: (out_dim)
        out_dim, in_dim = weight.shape
        num_params = out_dim * in_dim + out_dim
        ratio = float(eval(ratio)) if isinstance(ratio, str) else float(ratio)
        num_masked = int(num_params * ratio)

        # randomly select the optimized parameters
        masked_indexs = torch.randperm(num_params, generator=generator)[:num_masked]
        mask = torch.zeros(num_params, dtype=bool).scatter(dim=0, index=masked_indexs, value=True)
        mask = mask.reshape(out_dim, in_dim + 1)
        self.mask_weight = mask[:,:-1]
        self.mask_bias = mask[:,-1]

        self.optimized_weight = nn.Parameter(torch.masked_select(weight.detach(), mask=self.mask_weight))
        self.optimized_bias = nn.Parameter(torch.masked_select(bias.detach(), mask=self.mask_bias))

    def forward(self, x, weight, bias):
        self.mask_weight = self.mask_weight.to(weight.device)
        self.mask_bias = self.mask_bias.to(bias.device)

        if self.mask_weight.sum() > 0:
            weight = torch.masked_scatter(weight, mask=self.mask_weight, source=self.optimized_weight)
        if self.mask_bias.sum() > 0:
            bias = torch.masked_scatter(bias, mask=self.mask_bias, source=self.optimized_bias)
        return F.linear(x, weight, bias)

class AdaLoRA(nn.Module):
    """
    AdaLoRA (Adaptive Low-Rank Adaptation) - 自适应低秩适应
    
    核心思想：
    - 使用 SVD (奇异值分解) 分解适配器矩阵为三个部分：A (右奇异向量)、E (奇异值)、B (左奇异向量)
    - 通过重要性分数动态分配秩预算，将更多秩分配给更重要的层
    - 训练过程中逐渐减少总秩预算，收敛到目标秩
    
    计算公式：
        ΔW = B @ diag(E) @ A * scaling / rank
    
    与 LoRA 的区别：
    - LoRA: 固定秩，所有层使用相同的秩
    - AdaLoRA: 动态秩，根据重要性分配秩预算
    
    参数:
        in_dim: 输入维度
        out_dim: 输出维度
        init_r: 初始秩
        target_r: 目标秩
        alpha: 缩放系数
        dropout: dropout 率
    """
    def __init__(self, in_dim, out_dim, init_r=12, target_r=8, alpha=8, dropout=0.0, dtype=None):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.init_r = init_r
        self.target_r = target_r
        self.alpha = alpha
        self.dropout = nn.Dropout(dropout)
        
        # 计算缩放因子
        self.scaling = alpha
        
        # 初始化适配器参数
        # A: (init_r, in_dim) - 右奇异向量
        self.lora_A = nn.Parameter(torch.zeros(init_r, in_dim, dtype=dtype))
        # E: (init_r, 1) - 奇异值
        self.lora_E = nn.Parameter(torch.zeros(init_r, 1, dtype=dtype))
        # B: (out_dim, init_r) - 左奇异向量
        self.lora_B = nn.Parameter(torch.zeros(out_dim, init_r, dtype=dtype))
        # 当前秩
        self.ranknum = nn.Parameter(torch.tensor([init_r], dtype=torch.float32), requires_grad=False)
        
        # 初始化权重
        self.reset_parameters()

    @property
    def dtype(self):
        return self.lora_A.dtype

    def reset_parameters(self):
        """初始化适配器权重"""
        # 初始化 E 为零
        nn.init.zeros_(self.lora_E)
        # 初始化 A 和 B 为正态分布
        nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
        nn.init.normal_(self.lora_B, mean=0.0, std=0.02)

    def forward(self, x):
        """
        前向传播：output = base_output + F.linear(x, A * E) @ B.T * scaling / rank
        
        参数:
            x: 输入张量，shape: (batch, in_dim)
            
        返回:
            delta_output: 增量输出，shape: (batch, out_dim)
        """
        # 应用 dropout
        x = self.dropout(x)
        
        # 计算增量：x @ (A * E).T @ B.T = F.linear(F.linear(x, A * E), B)
        # A * E: (init_r, in_dim) * (init_r, 1) = (init_r, in_dim)
        # x @ (A * E).T: (batch, in_dim) @ (in_dim, init_r) = (batch, init_r)
        # (batch, init_r) @ B.T: (batch, init_r) @ (init_r, out_dim) = (batch, out_dim)
        x_projected = F.linear(x, self.lora_A * self.lora_E)
        delta_output = F.linear(x_projected, self.lora_B) * self.scaling / (self.ranknum + 1e-5)
        
        return delta_output

class VBLoRA(nn.Module):
    """
    VBLoRA (Vector-Based LoRA) - 基于向量的LoRA
    
    核心思想：
    - 使用向量库（vector bank）存储一组可训练的向量
    - 通过 Top-K 选择和 Softmax 加权，从向量库中组合出低秩矩阵 A 和 B
    - 相比标准 LoRA，VBLoRA 可以显著减少参数数量，同时保持或提升性能
    
    与 LoRA 的区别：
    - LoRA: 直接训练完整的低秩矩阵 A 和 B
    - VBLoRA: 训练向量库和 logits，通过组合得到 A 和 B
    
    计算流程：
    1. logits_A: (r, in_tile, num_vectors) -> Top-K -> Softmax -> 加权求和 -> A: (r, in_features)
    2. logits_B: (out_tile, r, num_vectors) -> Top-K -> Softmax -> 加权求和 -> B: (out_features, r)
    3. 权重更新: ΔW = B @ A
    
    其中 in_tile = in_features / vector_length, out_tile = out_features / vector_length
    
    论文: https://huggingface.co/papers/2405.15179
    
    参数:
        in_dim: 输入维度
        out_dim: 输出维度
        r: 秩（rank）
        num_vectors: 向量库中向量的数量
        vector_length: 每个向量的长度
        topk: Top-K 选择的 K 值
        vblora_vector_bank: 共享的向量库 (num_vectors, vector_length)
        logits_A: 用于组合矩阵 A 的 logits (r, in_tile, num_vectors)
        logits_B: 用于组合矩阵 B 的 logits (out_tile, r, num_vectors)
        init_logits_std: logits 的初始化标准差
    """
    def __init__(self, in_dim, out_dim, r, num_vectors, vector_length, topk=2,
                 vblora_dropout=0.0, vblora_vector_bank=None, logits_A=None, logits_B=None, 
                 init_logits_std=0.01, dtype=None):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.r = r
        self.num_vectors = num_vectors
        self.vector_length = vector_length
        self.topk = topk
        self.init_logits_std = init_logits_std
        self.dropout = nn.Dropout(vblora_dropout) if vblora_dropout > 0 else nn.Identity()

        if r is None or r <= 0:
            raise ValueError(f"r should be a positive integer, got {r}")
        if topk <= 0:
            raise ValueError(f"topk should be a positive integer, got {topk}")
        if topk > num_vectors:
            raise ValueError(f"topk ({topk}) should be <= num_vectors ({num_vectors})")
        
        # 检查输入/输出维度是否能被 vector_length 整除
        if in_dim % vector_length != 0:
            raise ValueError(f"in_dim {in_dim} 必须能被 vector_length {vector_length} 整除")
        if out_dim % vector_length != 0:
            raise ValueError(f"out_dim {out_dim} 必须能被 vector_length {vector_length} 整除")
        
        self.in_tile = in_dim // vector_length
        self.out_tile = out_dim // vector_length
        
        # 共享的向量库（由外部传入，所有层共享）
        self.vblora_vector_bank = vblora_vector_bank  # shape: (num_vectors, vector_length)
        
        # 可训练的 logits
        if logits_A is None:
            # logits_A: (r, in_tile, num_vectors)
            self.logits_A = nn.Parameter(torch.zeros(r, self.in_tile, num_vectors, dtype=dtype))
            # 使用正态分布初始化
            nn.init.normal_(self.logits_A, 0, init_logits_std)
        else:
            self.logits_A = logits_A
            
        if logits_B is None:
            # logits_B: (out_tile, r, num_vectors)
            self.logits_B = nn.Parameter(torch.zeros(self.out_tile, r, num_vectors, dtype=dtype))
            # 使用正态分布初始化
            nn.init.normal_(self.logits_B, 0, init_logits_std)
        else:
            self.logits_B = logits_B
        
    @property
    def dtype(self):
        if self.logits_A is not None:
            return self.logits_A.dtype
        elif self.vblora_vector_bank is not None:
            return self.vblora_vector_bank.dtype
        else:
            return torch.float32

    def _get_low_rank_matrix(self, logits, vector_bank, topk):
        """
        从向量库中组合出低秩矩阵
        
        核心逻辑：
        1. 对 logits 进行 Top-K 选择，得到 top_k_logits 和 indices
        2. 对 top_k_logits 应用 Softmax，得到权重
        3. 根据 indices 从向量库中取出对应的向量
        4. 加权求和得到最终的矩阵
        
        参数:
            logits: 可训练的 logits，shape: (..., num_vectors)
            vector_bank: 向量库，shape: (num_vectors, vector_length)
            topk: Top-K 选择的数量
            
        返回:
            组合出的矩阵，shape: (..., vector_length)
        """
        top_k_logits, indices = logits.topk(topk, dim=-1)
        topk_weights = F.softmax(top_k_logits, dim=-1)
        return (topk_weights.unsqueeze(-1) * vector_bank[indices]).sum(-2)

    def _get_lora_matrices(self):
        """
        获取 LoRA 矩阵 A 和 B
        
        从 logits 和向量库中动态组合出矩阵 A 和 B。
        
        返回:
            (A, B) 元组，其中 A: (r, in_features)，B: (out_features, r)
        """
        if self.vblora_vector_bank is None:
            raise ValueError("vblora_vector_bank 不能为 None")
        
        vector_bank = self.vblora_vector_bank.to(self.logits_A.device)
        
        # 组合矩阵 A: (rank, in_tile, vector_length) -> (rank, in_tile x vector_length) = (r, in_features)
        A = self._get_low_rank_matrix(self.logits_A, vector_bank, self.topk).reshape(self.r, -1)
        
        # 组合矩阵 B: (out_tile, rank, vector_length) -> (out_tile, vector_length, rank) -> (out_tile x vector_length, rank) = (out_features, r)
        B = (
            self._get_low_rank_matrix(self.logits_B, vector_bank, self.topk)
            .transpose(1, 2)
            .reshape(-1, self.r)
        )
        return A, B

    def forward(self, x):
        """
        前向传播
        
        计算: output = B @ A @ x * scaling
        
        其中:
            A: 从向量库组合出的矩阵，shape (r, in_dim)
            B: 从向量库组合出的矩阵，shape (out_dim, r)
        
        输入 x: (batch, in_dim)
        输出: (batch, out_dim)
        """
        # 从向量库中组合出矩阵 A 和 B
        A, B = self._get_lora_matrices()
        
        # VBLoRA计算: B @ A @ x
        # 步骤1: x @ A.T -> (batch, in_dim) @ (in_dim, r) -> (batch, r)
        # 步骤2: (x @ A.T) @ B.T -> (batch, r) @ (r, out_dim) -> (batch, out_dim)
        
        x = self.dropout(x)
        # 计算: x @ A.T -> (batch, in_dim) @ (in_dim, r) -> (batch, r)
        x_projected = F.linear(x, A)
        
        # 计算: (x @ A.T) @ B.T -> (batch, r) @ (r, out_dim) -> (batch, out_dim)
        x_output = F.linear(x_projected, B)
        
        return x_output

class VeRA(nn.Module):
    """VeRA (fixed random projection + trainable scaling vectors)."""

    def __init__(
        self,
        in_dim,
        r,
        out_dim=None,
        vera_A=None,
        vera_B=None,
        lambda_d=None,
        lambda_b=None,
        d_initial=0.1,
        vera_dropout=0.0,
        dtype=None,
    ):
        super().__init__()
        if r is None or r <= 0:
            raise ValueError(f"VeRA rank r should be a positive integer, got {r}")

        self.in_dim = in_dim
        self.out_dim = in_dim if out_dim is None else out_dim
        self.r = r
        self.vera_A = vera_A
        self.vera_B = vera_B
        self.dropout = nn.Dropout(vera_dropout) if vera_dropout > 0 else nn.Identity()

        if lambda_d is None:
            self.lambda_d = nn.Parameter(torch.full((r,), d_initial, dtype=dtype))
        else:
            self.lambda_d = lambda_d

        if lambda_b is None:
            self.lambda_b = nn.Parameter(torch.zeros(self.out_dim, dtype=dtype))
        else:
            self.lambda_b = lambda_b

    @property
    def dtype(self):
        return self.lambda_d.dtype

    def forward(self, x):
        if self.vera_A is None or self.vera_B is None:
            raise ValueError("VeRA requires shared projection matrices vera_A and vera_B.")

        sliced_A = self.vera_A[:self.r, :self.in_dim].to(x.device, x.dtype)
        sliced_B = self.vera_B[:self.out_dim, :self.r].to(x.device, x.dtype)

        x = self.dropout(x)
        x_projected = F.linear(x, sliced_A)
        x_scaled = x_projected * self.lambda_d.unsqueeze(0)
        x_output = F.linear(x_scaled, sliced_B)
        x_output = x_output * self.lambda_b.unsqueeze(0)
        return x_output

class ABBA(nn.Module):
    """ABBA adapter with dual low-rank factors and Khatri-Rao composition."""

    def __init__(
        self,
        in_dim,
        out_dim,
        r1=4,
        r2=4,
        alpha1=8,
        alpha2=8,
        dropout=0.0,
        init_weight=None,
        dtype=None,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.r1 = r1
        self.r2 = r2
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.dropout = nn.Dropout(dropout)

        self.scaling1 = math.sqrt(alpha1)
        self.scaling2 = math.sqrt(alpha2)

        self.lora_A1 = nn.Parameter(torch.zeros(r1, in_dim, dtype=dtype))
        self.lora_B1 = nn.Parameter(torch.zeros(out_dim, r1, dtype=dtype))
        self.lora_A2 = nn.Parameter(torch.zeros(r2, in_dim, dtype=dtype))
        self.lora_B2 = nn.Parameter(torch.zeros(out_dim, r2, dtype=dtype))

        self.reset_parameters(init_weight=init_weight)

    @property
    def dtype(self):
        return self.lora_A1.dtype

    def _init_weights_svd_mixed(self, init_weight):
        """Match original ABBA init: SVD(A1/B1) + Kaiming(A2) + Zero(B2)."""
        W0 = init_weight.detach()
        if W0.shape != (self.out_dim, self.in_dim):
            raise ValueError(
                f"ABBA init_weight shape mismatch: expected {(self.out_dim, self.in_dim)}, got {tuple(W0.shape)}"
            )

        original_dtype = self.lora_A1.dtype
        original_device = self.lora_A1.device
        W0 = W0.to(dtype=torch.float32, device=original_device)

        q = min(self.r1, W0.shape[0], W0.shape[1])
        if q <= 0:
            raise ValueError(f"Invalid ABBA rank for SVD init: r1={self.r1}")

        U1, S1, V1 = torch.svd_lowrank(W0, q=q, niter=10)
        S1_sqrt = torch.pow(S1, 0.5).unsqueeze(1)
        A1_svd = (V1.T * S1_sqrt).contiguous()  # [q, in_dim]
        B1_svd = (U1 * S1_sqrt.T).contiguous()  # [out_dim, q]

        A1_data = torch.zeros(self.r1, self.in_dim, dtype=torch.float32, device=original_device)
        B1_data = torch.zeros(self.out_dim, self.r1, dtype=torch.float32, device=original_device)
        A1_data[:q, :] = A1_svd
        B1_data[:, :q] = B1_svd

        A2_data = nn.init.kaiming_uniform_(
            torch.randn(self.r2, self.in_dim, dtype=torch.float32, device=original_device),
            a=math.sqrt(5),
        )
        B2_data = torch.zeros(self.out_dim, self.r2, dtype=torch.float32, device=original_device)

        self.lora_A1.data.copy_(A1_data.to(dtype=original_dtype))
        self.lora_B1.data.copy_(B1_data.to(dtype=original_dtype))
        self.lora_A2.data.copy_(A2_data.to(dtype=original_dtype))
        self.lora_B2.data.copy_(B2_data.to(dtype=original_dtype))

    def reset_parameters(self, init_weight=None):
        if init_weight is not None:
            self._init_weights_svd_mixed(init_weight)
            return

        nn.init.kaiming_uniform_(self.lora_A1, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A2, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B1)
        nn.init.zeros_(self.lora_B2)

    @staticmethod
    def _khatri_rao(B1, B2):
        d_out, r1 = B1.shape
        _, r2 = B2.shape
        return (B1.unsqueeze(2) * B2.unsqueeze(1)).reshape(d_out, r1 * r2)

    @staticmethod
    def _khatri_rao_A(A1, A2):
        r1, d_in = A1.shape
        r2, _ = A2.shape
        return (A1.unsqueeze(1) * A2.unsqueeze(0)).reshape(r1 * r2, d_in)

    def forward(self, x):
        x = self.dropout(x)

        A1, B1 = self.lora_A1, self.lora_B1 * self.scaling1
        A2, B2 = self.lora_A2, self.lora_B2 * self.scaling2

        B_star = self._khatri_rao(B1, B2)
        A_star = self._khatri_rao_A(A1, A2)

        x_projected = F.linear(x, A_star)
        delta_output = F.linear(x_projected, B_star)
        return delta_output

class FourierFT(nn.Module):
    """FourierFT delta branch for Linear layers."""

    def __init__(
        self,
        in_dim,
        out_dim,
        n_frequency=1000,
        scaling=150.0,
        random_loc_seed=777,
        init_weights=False,
        dtype=None,
    ):
        super().__init__()
        if n_frequency <= 0:
            raise ValueError(f"n_frequency must be > 0, got {n_frequency}")
        if n_frequency > in_dim * out_dim:
            raise ValueError(
                f"n_frequency must be <= in_dim*out_dim ({in_dim*out_dim}), got {n_frequency}"
            )

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_frequency = int(n_frequency)
        self.scaling = float(scaling)

        perm = torch.randperm(
            out_dim * in_dim,
            generator=torch.Generator().manual_seed(int(random_loc_seed)),
        )[: self.n_frequency]
        indices = torch.stack([perm // in_dim, perm % in_dim], dim=0)
        self.register_buffer("indices", indices, persistent=True)

        self.spectrum = nn.Parameter(torch.randn(self.n_frequency, dtype=dtype))
        if init_weights:
            nn.init.zeros_(self.spectrum)

    @property
    def dtype(self):
        return self.spectrum.dtype

    def _delta_weight(self):
        # ifft2 is numerically more stable in float32 on many setups.
        spectrum = self.spectrum
        dense_spectrum = torch.zeros(
            self.out_dim, self.in_dim, device=spectrum.device, dtype=torch.float32
        )
        idx = self.indices.to(device=spectrum.device)
        dense_spectrum[idx[0], idx[1]] = spectrum.float()
        delta = torch.fft.ifft2(dense_spectrum).real * self.scaling
        return delta.to(dtype=spectrum.dtype)

    def forward(self, x):
        delta_w = self._delta_weight().to(device=x.device)
        x = x.to(delta_w.dtype)
        return F.linear(x, delta_w)

class UniLoRA(nn.Module):
    """
    UniLoRA (Universal Low-Rank Adaptation) - 统一低秩适应
    
    核心思想：
    - 不直接学习完整的LoRA矩阵A和B，而是通过共享的向量库(theta_d)和索引来重构
    - 使用稀疏等距投影矩阵实现全局参数共享
    - 只需要训练一个紧凑的向量即可适配整个模型
    
    工作原理：
    1. 初始化一个向量库 theta_d (长度为theta_d_length)
    2. 为每一层的A矩阵和B矩阵生成索引，指向向量库中的特定位置
    3. 训练过程中只更新向量库中的参数
    4. 推理时：A = theta_d[indices_A] * scales_A, B = theta_d[indices_B] * scales_B
    
    参数:
        in_dim: 输入维度
        bottle_dim: 瓶颈维度(秩r)
        theta_d: 共享的向量库参数 (nn.Parameter)
        indices_A: A矩阵的索引 (torch.Tensor)
        indices_B: B矩阵的索引 (torch.Tensor)
        scales_A: A矩阵的缩放因子 (torch.Tensor)
        scales_B: B矩阵的缩放因子 (torch.Tensor)
    """
    def __init__(self, in_dim, bottle_dim, theta_d=None, indices_A=None, indices_B=None, 
                 scales_A=None, scales_B=None, dtype=None):
        super().__init__()
        self.in_dim = in_dim
        self.bottle_dim = bottle_dim
        
        # 共享的向量库参数 (由外部传入，实现全局共享)
        self.theta_d = theta_d
        
        # 索引和缩放因子 (由外部传入)
        self.register_buffer('indices_A', indices_A)
        self.register_buffer('indices_B', indices_B)
        self.register_buffer('scales_A', scales_A)
        self.register_buffer('scales_B', scales_B)
        
        # 缩放系数 (与标准LoRA一致)
        self.scaling = 1.0 / bottle_dim

    @property
    def dtype(self):
        return self.theta_d.dtype if self.theta_d is not None else torch.float32

    def forward(self, x):
        """
        前向传播：通过索引从向量库重构LoRA矩阵
        
        计算: output = x @ A @ B * scaling
        其中: A = theta_d[indices_A] * scales_A, shape: (in_dim, bottle_dim)
              B = theta_d[indices_B] * scales_B, shape: (bottle_dim, in_dim)
        
        输入 x: (batch, in_dim)
        输出: (batch, in_dim)
        """
        # 从向量库中重构A和B矩阵
        # indices_A: (in_dim, bottle_dim), A: (in_dim, bottle_dim)
        # indices_B: (bottle_dim, in_dim), B: (bottle_dim, in_dim)
        theta_d = self.theta_d
        scale_a = self.scales_A.to(device=theta_d.device, dtype=theta_d.dtype)
        scale_b = self.scales_B.to(device=theta_d.device, dtype=theta_d.dtype)

        A = theta_d[self.indices_A.long()] * scale_a
        B = theta_d[self.indices_B.long()] * scale_b
        
        # 标准LoRA计算: x @ A @ B
        # x: (batch, in_dim), A: (in_dim, bottle_dim) -> x @ A: (batch, bottle_dim)
        # (batch, bottle_dim) @ B: (bottle_dim, in_dim) -> (batch, in_dim)
        x = x.to(A.dtype)
        x = x @ A
        x = x @ B
        x = self.scaling * x
        return x
