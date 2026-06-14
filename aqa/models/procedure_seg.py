import torch
import torch.nn.functional as F


@torch.no_grad()
def _greedy_topk_peaks(score_1d: torch.Tensor, k: int, min_gap: int):
    """
    从一维得分序列中贪心选择 k 个峰值位置，且任意两个峰至少间隔 min_gap
    """
    T = int(score_1d.numel())
    if k <= 0 or T <= 0:
        return []

    vals, idx = torch.sort(score_1d, descending=True)
    chosen = []

    for i in idx.tolist():
        if i <= 0 or i >= T - 1:
            continue

        ok = True
        for c in chosen:
            if abs(i - c) < min_gap:
                ok = False
                break

        if ok:
            chosen.append(i)
            if len(chosen) >= k:
                break

    chosen.sort()
    return chosen


def _ensure_k_segments_from_cuts(cuts, T: int, K: int):
    """
    将 cuts 转成 K 段；若不足 K 段则继续拆最长段，若超过 K 段则截断。
    """
    cuts = sorted(set(int(x) for x in cuts if 0 <= int(x) <= T))
    if len(cuts) == 0 or cuts[0] != 0:
        cuts = [0] + cuts
    if cuts[-1] != T:
        cuts = cuts + [T]

    segs = []
    for i in range(len(cuts) - 1):
        s, e = int(cuts[i]), int(cuts[i + 1])
        if e <= s:
            e = min(s + 1, T)
        segs.append((s, e))

    while len(segs) < K:
        lens = [e - s for (s, e) in segs]
        j = int(torch.tensor(lens).argmax().item())
        s, e = segs[j]
        if e - s <= 1:
            break
        mid = (s + e) // 2
        segs[j:j + 1] = [(s, mid), (mid, e)]

    segs = segs[:K]

    fixed = []
    for s, e in segs:
        s = max(0, min(int(s), T - 1))
        e = max(s + 1, min(int(e), T))
        fixed.append((s, e))

    return fixed


@torch.no_grad()
def feature_change_boundaries(
    Fseq: torch.Tensor,
    K: int,
    min_len: int = 2,
    smooth_ks: int = 5,
    return_scores: bool = False,
):
    """
    用时序特征变化做规则分段

    Args:
        Fseq: [B,T,D]
        K: 目标分段数
        min_len: 边界最小间隔
        smooth_ks: 差分平滑核大小
    """
    if Fseq.ndim != 3:
        raise ValueError(f"Fseq must be [B,T,D], got {tuple(Fseq.shape)}")

    B, T, D = Fseq.shape
    if K < 1:
        raise ValueError("K must be >= 1")

    if T < 2:
        bounds_batch = []
        for _ in range(B):
            segs = _ensure_k_segments_from_cuts([0, T], T=max(T, 1), K=K)
            bounds_batch.append(segs)
        if return_scores:
            dummy = Fseq.new_zeros(B, max(T - 1, 1))
            return bounds_batch, dummy
        return bounds_batch

    diff = (Fseq[:, 1:, :] - Fseq[:, :-1, :]).pow(2).sum(dim=-1).sqrt()  # [B,T-1]

    if smooth_ks > 1:
        pad = smooth_ks // 2
        diff_pad = F.pad(diff.unsqueeze(1), (pad, pad), mode="replicate").squeeze(1)
        kernel = torch.ones(smooth_ks, device=diff.device, dtype=diff.dtype) / float(smooth_ks)
        diff_smooth = F.conv1d(diff_pad.unsqueeze(1), kernel.view(1, 1, -1)).squeeze(1)
    else:
        diff_smooth = diff

    bounds_batch = []
    for b in range(B):
        peaks = _greedy_topk_peaks(diff_smooth[b], k=K - 1, min_gap=min_len)
        cuts = [0] + [p + 1 for p in peaks] + [T]
        segs = _ensure_k_segments_from_cuts(cuts, T=T, K=K)
        bounds_batch.append(segs)

    if return_scores:
        return bounds_batch, diff_smooth
    return bounds_batch


def boundaries_to_mask(bounds_batch, T: int, device=None):
    """
    将分段边界转成 mask

    bounds_batch: List[List[(s,e)]], len=B
    return: [B,K,T]
    """
    B = len(bounds_batch)
    K = len(bounds_batch[0]) if B > 0 else 0
    mask = torch.zeros(B, K, T, device=device, dtype=torch.float32)

    for b in range(B):
        for k, (s, e) in enumerate(bounds_batch[b]):
            s = max(0, min(int(s), T - 1))
            e = max(s + 1, min(int(e), T))
            mask[b, k, s:e] = 1.0

    return mask


def masked_segment_pool(Fseq: torch.Tensor, seg_mask: torch.Tensor, eps: float = 1e-6):
    """
    对分段 mask 做加权池化

    Fseq: [B,T,D]
    seg_mask: [B,K,T]
    return: [B,K,D]
    """
    if Fseq.ndim != 3:
        raise ValueError(f"Fseq must be [B,T,D], got {tuple(Fseq.shape)}")
    if seg_mask.ndim != 3:
        raise ValueError(f"seg_mask must be [B,K,T], got {tuple(seg_mask.shape)}")

    B, T, D = Fseq.shape
    B2, K, T2 = seg_mask.shape
    if B != B2 or T != T2:
        raise ValueError(f"Shape mismatch: Fseq={tuple(Fseq.shape)}, seg_mask={tuple(seg_mask.shape)}")

    weight = seg_mask / (seg_mask.sum(dim=-1, keepdim=True) + eps)  # [B,K,T]
    pooled = torch.einsum("bkt,btd->bkd", weight, Fseq)
    return pooled