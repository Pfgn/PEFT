# 文件: probe_vit.py
"""Gradient probe: measure per-layer gradient norms for task relevance - Adapted for ViT."""

import gc
import re
from contextlib import nullcontext
from typing import Dict, List, Optional, Callable

import torch
import torch.nn.functional as F
import torch.utils.data
from torch.utils.data import DataLoader

from utils.losses import LogitAdjustedLoss


def _extract_vit_layer_idx(name: str, max_layers: int) -> Optional[int]:
    """Extract ViT layer index from a parameter name.

    支持 LIFT 框架中使用的 ViT 模型层命名格式：
    - CLIP ViT: transformer.resblocks[i] 或 resblocks[i]
    - timm ViT: blocks[i]
    """
    # CLIP ViT 可能的参数名称格式
    patterns = [
        r"\.transformer\.resblocks\.(\d+)\.",  # CLIP ViT with prefix
        r"\.resblocks\.(\d+)\.",  # CLIP ViT without prefix
        r"\.blocks\.(\d+)\.",  # timm ViT
        r"blocks\.(\d+)\.",  # timm ViT without leading dot
        r"layer\.(\d+)\.",  # BERT-style
    ]
    for pattern in patterns:
        match = re.search(pattern, name)
        if match:
            idx = int(match.group(1))
            if 0 <= idx < max_layers:
                return idx
    return None


def vit_gradient_probe(
    model: torch.nn.Module,
    train_loader: DataLoader,
    num_layers: int,
    probe_batches: int = 5,
    chunk_size: int = 8,
    device: Optional[torch.device] = None,
    compute_dtype: torch.dtype = torch.float16,
    seed: int = 42,
    layer_extractor: Callable = None,
    cls_num_list: Optional[List[int]] = None,
) -> Dict[int, float]:
    """Run a memory-bounded gradient probe for ViT models.
    
    适配 LIFT 框架的 ViT 模型，使用图像数据而不是文本数据。
    
    Args:
        model: ViT 模型，应该已经在指定设备上
        train_loader: 训练数据加载器，提供图像和标签
        num_layers: 模型中的 transformer 层数
        probe_batches: 用于探针的批次数，默认 5
        chunk_size: 一次启用梯度的层数，默认 8，用于控制内存使用
        device: 设备，如果未指定则从模型推断
        compute_dtype: 混合精度计算类型，仅在 CUDA 上使用
        seed: 探针批次采样的随机种子
        layer_extractor: 可选的层索引提取函数，默认使用 _extract_vit_layer_idx
        
    Returns:
        Mapping from layer index to accumulated gradient norm.
    """
    # 参数验证
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    if probe_batches <= 0:
        raise ValueError("probe_batches must be positive")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    # 确定设备并确保模型在该设备上
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    
    # 将模型移动到指定设备上
    model = model.to(device)

    # 使用提供的提取器或默认的 ViT 提取器
    if layer_extractor is None:
        layer_extractor = lambda name: _extract_vit_layer_idx(name, num_layers)

    # 初始化层梯度范数字典
    layer_norms: Dict[int, float] = {i: 0.0 for i in range(num_layers)}

    # 验证层索引提取是否工作 - 检查所有参数
    test_params = list(model.named_parameters())
    print(f"Total parameters: {len(test_params)}")

    # 打印所有不匹配层索引的参数（用于调试）
    unmatched_count = 0
    matched_count = 0
    first_matched_name = None
    for name, _ in test_params:
        layer_idx = layer_extractor(name)
        if layer_idx is not None:
            matched_count += 1
            if first_matched_name is None:
                first_matched_name = name
        else:
            unmatched_count += 1
            if unmatched_count <= 5:
                print(f"  Unmatched: {name}")

    print(f"Matched: {matched_count}, Unmatched: {unmatched_count}")
    if first_matched_name:
        print(f"First matched parameter: {first_matched_name}")

    if matched_count == 0:
        print("WARNING: Failed to extract layer indices. Using default layer selection (all layers).")
        print(f"Sample parameter names: {[name for name, _ in test_params[:15]]}")
        return layer_norms  # 返回默认的全零字典，使用默认层选择

    # 创建数据加载器，用于采样探针数据
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        train_loader.dataset,
        batch_size=1,  # 批大小为 1，减少内存使用
        shuffle=True,
        drop_last=True,
        num_workers=0,
        generator=generator,
    )

    # 采样探针数据
    probe_data: List[dict] = []
    for i, batch in enumerate(loader):
        if i >= probe_batches:
            break
        probe_data.append(batch)

    # # 分块处理层，控制内存使用
    # # 首先打印一些参数名称用于调试
    # print("Sample parameter names:")
    # for i, (name, param) in enumerate(model.named_parameters()):
    #     if i < 5:
    #         print(f"  {name}")
    #     layer_idx = layer_extractor(name)
    #     if layer_idx is not None and i < 5:
    #         print(f"    -> layer_idx={layer_idx}")
    
    for chunk_start in range(0, num_layers, chunk_size):
        chunk_end = min(chunk_start + chunk_size, num_layers)
        print(f"Processing layers {chunk_start} to {chunk_end-1}")

        # 为当前块中的层启用梯度计算
        for name, param in model.named_parameters():
            layer_idx = layer_extractor(name)
            in_chunk = layer_idx is not None and chunk_start <= layer_idx < chunk_end
            if param.is_floating_point():
                param.requires_grad_(in_chunk)

        # 设置模型为训练模式
        model.train()
        
        # 使用采样的批次进行前向传播和反向传播
        for batch in probe_data:
            # LIFT 框架中的数据格式
            # 支持两种格式：
            # 1. 字典格式：{'images': ..., 'labels': ...}
            # 2. 元组格式：(images, labels)
            if isinstance(batch, dict):
                images = batch['images'].to(device)
                labels = batch['labels'].to(device)
            else:
                # 处理不同长度的元组
                if len(batch) == 2:
                    images, labels = batch
                else:
                    # 取前两个元素，忽略其他信息
                    images, labels = batch[0], batch[1]
                images = images.to(device)
                labels = labels.to(device)
            
            # 混合精度上下文管理器
            # 检查模型参数的数据类型，如果模型是 float32，则不使用 autocast
            model_dtype = next(model.parameters()).dtype
            if model_dtype == torch.float32:
                # 模型是 float32，不使用混合精度以避免类型不匹配
                autocast_ctx = nullcontext()
            else:
                # 模型是 float16 或其他类型，使用混合精度
                autocast_ctx = (
                    torch.amp.autocast("cuda", dtype=compute_dtype)
                    if device.type == "cuda"
                    else nullcontext()
                )
            
            with autocast_ctx:
                # 前向传播，获取 logits
                outputs = model(images)
                logits = outputs['logits'] if isinstance(outputs, dict) else outputs
                
                
                # 检查标签范围
                n_classes = logits.shape[1]
                labels = labels.clamp(0, n_classes - 1)
                
                # 打印调试信息
                print(f"Logits shape: {logits.shape}, Labels shape: {labels.shape}")
                print(f"Labels min: {labels.min().item()}, max: {labels.max().item()}")
                
                # 使用分类损失进行反向传播
                if cls_num_list is not None:
                    # 使用 LA 损失
                    cls_num_tensor = torch.tensor(cls_num_list, dtype=torch.float32, device=device)
                    la_loss = LogitAdjustedLoss(cls_num_list=cls_num_tensor)
                    print(f"LA Loss: {la_loss}")
                    print(f"Logits: {logits}")
                    print(f"Labels: {labels}")
                    loss = la_loss(logits, labels)
                else:
                    # 回退到普通交叉熵损失
                    loss = F.cross_entropy(logits, labels)
            
            # 反向传播
            loss.backward(retain_graph=True)

            # 累积每一层的梯度范数
            for name, param in model.named_parameters():
                if param.grad is None:
                    continue
                layer_idx = layer_extractor(name)
                if layer_idx is not None:
                    layer_norms[layer_idx] += param.grad.float().norm().item()

            # 清空梯度
            model.zero_grad()

        # 清理内存
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 禁用所有参数的梯度计算
    for param in model.parameters():
        if param.is_floating_point():
            param.requires_grad_(False)

    return layer_norms