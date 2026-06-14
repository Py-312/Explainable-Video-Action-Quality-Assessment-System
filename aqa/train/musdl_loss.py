import torch
import torch.nn.functional as F

def make_gaussian_label(score, bin_values, sigma=0.5):
    """
    score: [B] or [B,...]
    bin_values: [M]
    return: [..., M]
    """
    while score.ndim < 2:
        score = score.unsqueeze(-1)
    diff = bin_values.view(*([1] * (score.ndim - 1)), -1) - score.unsqueeze(-1)
    dist = torch.exp(-0.5 * (diff / sigma) ** 2)
    dist = dist / (dist.sum(dim=-1, keepdim=True) + 1e-12)
    return dist

def kl_div_loss_from_probs(pred_prob, target_prob):
    pred_log = torch.log(pred_prob + 1e-12)
    return F.kl_div(pred_log, target_prob, reduction="batchmean")