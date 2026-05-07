"""Layer selection: rank layers by gradient norm and pick the top-k percent."""

from typing import Dict, List


def select_layers(
    layer_scores: Dict[int, float],
    top_pct: float = 50,
) -> List[int]:
    """Select the top ``top_pct`` percent of layers by gradient norm.

    Args:
        layer_scores: Mapping from layer index to gradient norm, as returned by gradient_probe().
        top_pct: Percentage of layers to select, inclusive range 1-100.

    Returns:
        Sorted list of selected layer indices.
    """
    # 参数验证
    if not layer_scores:
        raise ValueError("layer_scores must contain at least one layer score")
    if not 1 <= top_pct <= 100:
        raise ValueError("top_pct must be between 1 and 100")

    # 计算总层数和需要选择的层数
    num_layers = len(layer_scores)
    # 计算需要选择的层数，确保至少选择一层
    top_k = max(int(num_layers * top_pct / 100), 1)
    print(f"Total layers: {num_layers}, Selecting top {top_k} layers ({top_pct}%)")

    # 按梯度范数降序排序
    # layer_scores.items() 返回 (层索引, 梯度范数) 的元组
    # key=lambda x: x[1] 表示按元组的第二个元素（梯度范数）排序
    # reverse=True 表示降序排序
    indexed = sorted(layer_scores.items(), key=lambda x: x[1], reverse=True)
    
    # 选择前 top_k 层的索引，并按升序排序
    # [idx for idx, _ in indexed[:top_k]] 提取前 top_k 层的索引
    # sorted() 对索引进行升序排序，确保层的顺序正确
    selected = sorted([idx for idx, _ in indexed[:top_k]])
    
    print(f"Selected layers: {selected}")
    return selected
