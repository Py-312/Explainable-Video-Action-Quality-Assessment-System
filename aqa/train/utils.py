# aqa/train/utils.py
import numpy as np
import torch

def spearman_corr(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    pred, gt: 1D numpy arrays
    """
    pred = pred.reshape(-1)
    gt = gt.reshape(-1)
    if pred.size < 2:
        return 0.0

    # rank
    pred_rank = pred.argsort().argsort().astype(np.float64)
    gt_rank = gt.argsort().argsort().astype(np.float64)

    pred_rank -= pred_rank.mean()
    gt_rank -= gt_rank.mean()
    denom = (np.sqrt((pred_rank ** 2).sum()) * np.sqrt((gt_rank ** 2).sum()))
    if denom < 1e-12:
        return 0.0
    return float((pred_rank * gt_rank).sum() / denom)

def ensure_tensor(x, device=None, dtype=None):
    if isinstance(x, torch.Tensor):
        t = x
    else:
        t = torch.tensor(x)
    if device is not None:
        t = t.to(device)
    if dtype is not None:
        t = t.to(dtype)
    return t

def norm_tensor(x: torch.Tensor, mn: float, mx: float, eps: float = 1e-12) -> torch.Tensor:
    mn_t = torch.tensor(float(mn), device=x.device, dtype=x.dtype)
    mx_t = torch.tensor(float(mx), device=x.device, dtype=x.dtype)
    return (x - mn_t) / (mx_t - mn_t + eps)

def denorm_tensor(x: torch.Tensor, mn: float, mx: float) -> torch.Tensor:
    mn_t = torch.tensor(float(mn), device=x.device, dtype=x.dtype)
    mx_t = torch.tensor(float(mx), device=x.device, dtype=x.dtype)
    return x * (mx_t - mn_t) + mn_t