import os
import json
import sys
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from aqa.data.mtl_aqa_dataset import MTLAQADataset
from aqa.train.utils import spearman_corr
from aqa.models.model_stage_judge import ExplainableMUSDLStageAQA
from aqa.train.musdl_loss import make_gaussian_label, kl_div_loss_from_probs


def compute_norms(train_ann: str):
    data = json.load(open(train_ann, "r", encoding="utf-8"))

    final_scores = [float(x["final_score"]) for x in data]
    final_min, final_max = min(final_scores), max(final_scores)
    if final_max <= final_min:
        final_max = final_min + 1.0

    judge_mat = np.array(
        [[float(v) for v in x["judge_scores"]] for x in data],
        dtype=np.float32
    )  # [N,7]
    judge_min = judge_mat.min(axis=0).astype(np.float32)  # [7]
    judge_max = judge_mat.max(axis=0).astype(np.float32)  # [7]
    judge_max = np.maximum(judge_max, judge_min + 1e-6)

    return {
        "final": {"min": float(final_min), "max": float(final_max)},
        "judge": {"min": judge_min, "max": judge_max},
    }


def norm_torch(x: torch.Tensor, mn: float, mx: float, eps: float = 1e-12) -> torch.Tensor:
    mn_t = torch.tensor(float(mn), device=x.device, dtype=x.dtype)
    mx_t = torch.tensor(float(mx), device=x.device, dtype=x.dtype)
    return (x - mn_t) / (mx_t - mn_t + eps)


def denorm_np(x, mn, mx):
    x = np.asarray(x, dtype=np.float32)
    return x * (mx - mn) + mn


def pearson_corr(pred, gt):
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1)

    pred = pred - pred.mean()
    gt = gt - gt.mean()

    denom = (np.sqrt((pred ** 2).sum()) * np.sqrt((gt ** 2).sum())) + 1e-12
    return float((pred * gt).sum() / denom)


def compute_metrics(pred_raw, gt_raw, judge_pred_raw=None, judge_gt_raw=None, uncertainty=None):
    pred_raw = np.asarray(pred_raw, dtype=np.float64).reshape(-1)
    gt_raw = np.asarray(gt_raw, dtype=np.float64).reshape(-1)

    mae = float(np.mean(np.abs(pred_raw - gt_raw)))
    rmse = float(np.sqrt(np.mean((pred_raw - gt_raw) ** 2)))

    # 按当前测试集真实分数范围归一化
    score_range = float(gt_raw.max() - gt_raw.min())
    if score_range <= 1e-12:
        score_range = 1.0
    rl2 = float(np.mean(np.abs(pred_raw - gt_raw) / score_range))

    plcc = pearson_corr(pred_raw, gt_raw)

    metrics = {
        "plcc": plcc,
        "mae": mae,
        "rmse": rmse,
        "rl2": rl2,
    }

    if judge_pred_raw is not None and judge_gt_raw is not None:
        judge_pred_raw = np.asarray(judge_pred_raw, dtype=np.float64)
        judge_gt_raw = np.asarray(judge_gt_raw, dtype=np.float64)
        metrics["judge_mae"] = float(np.mean(np.abs(judge_pred_raw - judge_gt_raw)))
    else:
        metrics["judge_mae"] = -1.0

    if uncertainty is not None:
        uncertainty = np.asarray(uncertainty, dtype=np.float64).reshape(-1)
        metrics["uncertainty_mean"] = float(np.mean(uncertainty))
        metrics["uncertainty_std"] = float(np.std(uncertainty))
    else:
        metrics["uncertainty_mean"] = -1.0
        metrics["uncertainty_std"] = -1.0

    return metrics


def build_stage_target_dist(judge_gt_raw: torch.Tensor, bin_values: torch.Tensor, K: int, sigma: float = 0.35):
    """
    judge_gt_raw: [B,7]
    bin_values: [num_bins]
    return: [B,K,7,num_bins]
    """
    target_per_judge = make_gaussian_label(judge_gt_raw, bin_values, sigma=sigma)  # [B,7,num_bins]
    stage_target = target_per_judge.unsqueeze(1).repeat(1, K, 1, 1)                # [B,K,7,num_bins]
    return stage_target


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    norms,
    jmin_t,
    jmax_t,
    K,
    lambda_judge=0.5,
    lambda_musdl=0.7,
    lambda_stage=0.2,
    sigma=0.35,
):
    model.eval()
    loss_fn = nn.MSELoss()

    preds_norm, gts_norm = [], []
    preds_raw, gts_raw = [], []
    judge_preds_raw, judge_gts_raw = [], []
    uncertainty_all = []

    total_loss = 0.0
    n = 0
    printed_debug = False

    worst_stage_hist = np.zeros(K, dtype=np.int64)

    for x, judge_gt_raw, dd, final_gt_norm, meta in loader:
        x = x.to(device, non_blocking=True)
        dd = dd.to(device, non_blocking=True).to(torch.float32).squeeze(-1)
        judge_gt_raw = judge_gt_raw.to(device, non_blocking=True).to(torch.float32)      # [B,7]
        final_gt_norm = final_gt_norm.to(device, non_blocking=True).to(torch.float32).squeeze(-1)  # [B]

        out = model(x, dd)

        pred_judge_raw = out["pred_judge_raw"]       # [B,7]
        pred_final_raw = out["pred_final_raw"]       # [B]
        stage_score_raw = out["stage_score_raw"]     # [B,K]
        stage_judge_probs = out["stage_judge_probs"] # [B,K,7,num_bins]
        worst_stage = out.get("worst_stage", None)
        keyframe_indices = out.get("keyframe_indices", None)
        uncertainty = out.get("uncertainty", None)

        pred_final_norm = norm_torch(pred_final_raw, norms["final"]["min"], norms["final"]["max"])

        judge_gt_norm = (judge_gt_raw - jmin_t) / (jmax_t - jmin_t + 1e-12)
        pred_judge_norm = (pred_judge_raw - jmin_t) / (jmax_t - jmin_t + 1e-12)

        stage_target_dist = build_stage_target_dist(
            judge_gt_raw=judge_gt_raw,
            bin_values=model.bin_values,
            K=K,
            sigma=sigma,
        )

        loss_f = loss_fn(pred_final_norm, final_gt_norm)
        loss_j = loss_fn(pred_judge_norm, judge_gt_norm)
        loss_musdl = kl_div_loss_from_probs(stage_judge_probs, stage_target_dist)

        # 轻量阶段约束：避免所有 stage 分数塌成完全一致
        stage_center = stage_score_raw.mean(dim=1, keepdim=True)
        loss_stage = ((stage_score_raw - stage_center) ** 2).mean()

        loss = (
            loss_f
            + lambda_judge * loss_j
            + lambda_musdl * loss_musdl
            + lambda_stage * loss_stage
        )

        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        n += bs

        preds_norm.append(pred_final_norm.detach().cpu().numpy())
        gts_norm.append(final_gt_norm.detach().cpu().numpy())

        preds_raw.append(pred_final_raw.detach().cpu().numpy())
        gts_raw.append(
            denorm_np(
                final_gt_norm.detach().cpu().numpy(),
                norms["final"]["min"],
                norms["final"]["max"],
            )
        )

        judge_preds_raw.append(pred_judge_raw.detach().cpu().numpy())
        judge_gts_raw.append(judge_gt_raw.detach().cpu().numpy())

        if uncertainty is not None:
            uncertainty_all.append(uncertainty.detach().cpu().numpy())

        if worst_stage is not None:
            ws = worst_stage.detach().cpu().numpy().astype(np.int64)
            for k in range(K):
                worst_stage_hist[k] += int((ws == k).sum())

        if (not printed_debug) and bs > 0:
            printed_debug = True

            vid = "unknown"
            try:
                if isinstance(meta, list) and len(meta) > 0 and isinstance(meta[0], dict):
                    vid = meta[0].get("video_id", meta[0].get("frame_dir", "unknown"))
                elif isinstance(meta, dict):
                    vid = meta.get("video_id", meta.get("frame_dir", "unknown"))
            except Exception:
                pass

            print(f"[DEBUG] example video_id={vid}")
            print(f"[DEBUG] stage_score_raw[0] (K={K}):", stage_score_raw[0].detach().cpu().numpy().round(3).tolist())

            if worst_stage is not None:
                print(f"[DEBUG] worst_stage[0]:", int(worst_stage[0].item()))
            if keyframe_indices is not None:
                print(f"[DEBUG] keyframe_indices[0]:", keyframe_indices[0].detach().cpu().tolist())
            if uncertainty is not None:
                print(f"[DEBUG] uncertainty[0]:", float(uncertainty[0].item()))

    preds_norm = np.concatenate(preds_norm, axis=0)
    gts_norm = np.concatenate(gts_norm, axis=0)
    preds_raw = np.concatenate(preds_raw, axis=0)
    gts_raw = np.concatenate(gts_raw, axis=0)
    judge_preds_raw = np.concatenate(judge_preds_raw, axis=0)
    judge_gts_raw = np.concatenate(judge_gts_raw, axis=0)
    uncertainty_np = np.concatenate(uncertainty_all, axis=0) if len(uncertainty_all) > 0 else None

    sp = spearman_corr(preds_norm, gts_norm)

    metrics = compute_metrics(
        pred_raw=preds_raw,
        gt_raw=gts_raw,
        judge_pred_raw=judge_preds_raw,
        judge_gt_raw=judge_gts_raw,
        uncertainty=uncertainty_np,
    )

    metrics["spearman"] = float(sp)
    metrics["worst_stage_hist"] = worst_stage_hist.tolist()

    return total_loss / max(n, 1), sp, metrics


def train_stage_judge(
    data_root="MTL-AQA",
    backbone="i3d",   # 固定使用 I3D
    i3d_ckpt="MTL-AQA/rgb_i3d_pretrained.pt",
    T_out=96,
    img_size=224,
    batch_size=2,
    lr=1e-4,
    epochs=120,
    num_workers=4,
    out_dir="runs/stage3_musdl_i3d_96",
    seed=42,
    K=3,
    log_every=50,
    num_bins=101,
    sigma=0.35,
    lambda_judge=0.5,
    lambda_musdl=0.7,
    lambda_stage=0.2,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    frames_root = os.path.join(data_root, "frames")
    train_ann = os.path.join(data_root, "ann", "train.json")
    test_ann = os.path.join(data_root, "ann", "test.json")

    norms = compute_norms(train_ann)

    train_ds = MTLAQADataset(
        frames_root,
        train_ann,
        T_out=T_out,
        img_size=img_size,
        score_norm=norms["final"],
        is_train=True,
    )
    test_ds = MTLAQADataset(
        frames_root,
        test_ann,
        T_out=T_out,
        img_size=img_size,
        score_norm=norms["final"],
        is_train=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] device:", device)
    print("[INFO] norms:", norms, "| train:", len(train_ds), "| test:", len(test_ds))
    print("[INFO] K:", K, "| backbone request:", backbone, "| T_out:", T_out, "| img_size:", img_size, "| batch:", batch_size)
    print("[INFO] num_bins:", num_bins, "| sigma:", sigma)
    print("[INFO] lambda_judge:", lambda_judge, "| lambda_musdl:", lambda_musdl, "| lambda_stage:", lambda_stage)
    print("[INFO] i3d_ckpt:", i3d_ckpt)

    model = ExplainableMUSDLStageAQA(
        backbone_name=backbone,
        feat_dim=512,
        hidden=384,
        num_judges=7,
        num_bins=num_bins,
        K=K,
        pretrained=True,
        dropout=0.10,
        min_seg_len=3,
        smooth_ks=7,
        score_min=0.0,
        score_max=10.0,
        i3d_ckpt=i3d_ckpt,
        num_heads=4,
    ).to(device)

    if hasattr(model, "backbone") and hasattr(model.backbone, "actual_name"):
        print("[INFO] actual backbone selected:", model.backbone.actual_name)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    loss_fn = nn.MSELoss()
    os.makedirs(out_dir, exist_ok=True)

    use_tqdm = sys.stdout.isatty()
    best_sp = -1.0

    jmin_t = torch.as_tensor(norms["judge"]["min"], device=device, dtype=torch.float32).view(1, 7)
    jmax_t = torch.as_tensor(norms["judge"]["max"], device=device, dtype=torch.float32).view(1, 7)

    for ep in range(1, epochs + 1):
        model.train()
        running, seen, step = 0.0, 0, 0

        it = (
            tqdm(train_loader, desc=f"Epoch {ep}/{epochs}", dynamic_ncols=True, leave=False, mininterval=0.5)
            if use_tqdm else train_loader
        )

        for batch in it:
            x, judge_gt_raw, dd, final_gt_norm, meta = batch

            x = x.to(device, non_blocking=True)
            dd = dd.to(device, non_blocking=True).to(torch.float32).squeeze(-1)
            judge_gt_raw = judge_gt_raw.to(device, non_blocking=True).to(torch.float32)
            final_gt_norm = final_gt_norm.to(device, non_blocking=True).to(torch.float32).squeeze(-1)

            out = model(x, dd)

            pred_judge_raw = out["pred_judge_raw"]          # [B,7]
            pred_final_raw = out["pred_final_raw"]          # [B]
            stage_score_raw = out["stage_score_raw"]        # [B,K]
            stage_judge_probs = out["stage_judge_probs"]    # [B,K,7,num_bins]

            pred_final_norm = norm_torch(pred_final_raw, norms["final"]["min"], norms["final"]["max"])

            judge_gt_norm = (judge_gt_raw - jmin_t) / (jmax_t - jmin_t + 1e-12)
            pred_judge_norm = (pred_judge_raw - jmin_t) / (jmax_t - jmin_t + 1e-12)

            stage_target_dist = build_stage_target_dist(
                judge_gt_raw=judge_gt_raw,
                bin_values=model.bin_values,
                K=K,
                sigma=sigma,
            )

            loss_f = loss_fn(pred_final_norm, final_gt_norm)
            loss_j = loss_fn(pred_judge_norm, judge_gt_norm)
            loss_musdl = kl_div_loss_from_probs(stage_judge_probs, stage_target_dist)

            # 轻量阶段约束：避免所有 stage 分数塌成完全一致
            stage_center = stage_score_raw.mean(dim=1, keepdim=True)
            loss_stage = ((stage_score_raw - stage_center) ** 2).mean()

            loss = (
                loss_f
                + lambda_judge * loss_j
                + lambda_musdl * loss_musdl
                + lambda_stage * loss_stage
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            bs = x.size(0)
            running += float(loss.item()) * bs
            seen += bs
            step += 1

            if use_tqdm:
                it.set_postfix(
                    loss=f"{running / max(seen, 1):.6f}",
                    lf=f"{loss_f.item():.6f}",
                    lj=f"{loss_j.item():.6f}",
                    lm=f"{loss_musdl.item():.6f}",
                    ls=f"{loss_stage.item():.6f}",
                )
            else:
                if step % log_every == 0:
                    print(
                        f"[Train] ep={ep} step={step}/{len(train_loader)} "
                        f"loss={running / max(seen, 1):.6f} "
                        f"lf={loss_f.item():.6f} "
                        f"lj={loss_j.item():.6f} "
                        f"lm={loss_musdl.item():.6f} "
                        f"ls={loss_stage.item():.6f}"
                    )

        if use_tqdm:
            it.close()

        val_loss, val_sp, val_metrics = evaluate(
            model=model,
            loader=test_loader,
            device=device,
            norms=norms,
            jmin_t=jmin_t,
            jmax_t=jmax_t,
            K=K,
            lambda_judge=lambda_judge,
            lambda_musdl=lambda_musdl,
            lambda_stage=lambda_stage,
            sigma=sigma,
        )

        print(
            f"[VAL] epoch={ep} "
            f"loss={val_loss:.6f} "
            f"SRCC={val_metrics['spearman']:.4f} "
            f"PLCC={val_metrics['plcc']:.4f} "
            f"MAE={val_metrics['mae']:.4f} "
            f"RMSE={val_metrics['rmse']:.4f} "
            f"RL2={val_metrics['rl2']:.4f} "
            f"JudgeMAE={val_metrics['judge_mae']:.4f} "
            f"UncMean={val_metrics['uncertainty_mean']:.4f}"
        )
        print(f"[VAL] worst_stage_hist={val_metrics['worst_stage_hist']}")

        if val_sp > best_sp:
            best_sp = val_sp
            ckpt = {
                "epoch": ep,
                "model": model.state_dict(),
                "norms": {
                    "final": norms["final"],
                    "judge": {
                        "min": norms["judge"]["min"].tolist(),
                        "max": norms["judge"]["max"].tolist(),
                    },
                },
                "K": K,
                "backbone_request": backbone,
                "backbone_actual": getattr(model.backbone, "actual_name", backbone),
                "i3d_ckpt": i3d_ckpt,
                "T_out": T_out,
                "img_size": img_size,
                "lr": lr,
                "batch_size": batch_size,
                "seed": seed,
                "num_bins": num_bins,
                "sigma": sigma,
                "lambda_judge": lambda_judge,
                "lambda_musdl": lambda_musdl,
                "lambda_stage": lambda_stage,
                "best_metrics": val_metrics,
            }
            save_path = os.path.join(out_dir, "best.pt")
            torch.save(ckpt, save_path)
            print(f"[SAVE] best spearman={best_sp:.4f} -> {save_path}")

    print("[DONE] Best Spearman:", best_sp)


if __name__ == "__main__":
    train_stage_judge()