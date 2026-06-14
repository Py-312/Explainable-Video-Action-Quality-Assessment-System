import torch


def fuse_diving_score(judge_scores_raw: torch.Tensor, dd: torch.Tensor) -> torch.Tensor:
    """
    跳水规则融合：
    - 输入 7 个裁判分
    - 去掉最高 1 个和最低 1 个
    - 中间 5 个求和
    - 乘以 dd（难度系数）
    """
    if judge_scores_raw.ndim != 2 or judge_scores_raw.size(1) != 7:
        raise ValueError(f"judge_scores_raw must be [B,7], got {tuple(judge_scores_raw.shape)}")

    if dd.ndim == 2 and dd.size(1) == 1:
        dd = dd.squeeze(1)
    if dd.ndim != 1:
        raise ValueError(f"dd must be [B] or [B,1], got {tuple(dd.shape)}")

    sorted_scores, _ = torch.sort(judge_scores_raw, dim=1)   # [B,7]

    # 去掉最低1个和最高1个
    mid5 = sorted_scores[:, 1:6]                             # 保留中间5个

    final = mid5.sum(dim=1) * dd
    return final