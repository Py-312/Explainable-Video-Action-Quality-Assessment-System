import os
import shutil
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from aqa.models.model_stage_judge import ExplainableMUSDLStageAQA


_model = None
_device = None
_ckpt_cache = None


def load_model_once(
    ckpt_path="runs/stage3_musdl_auto/best.pt",
    device=None,
    project_root=None,
):
    global _model, _device, _ckpt_cache

    if _model is not None:
        return _model, _device, _ckpt_cache

    if project_root is None:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt_path = os.path.join(project_root, ckpt_path) if not os.path.isabs(ckpt_path) else ckpt_path
    ckpt = torch.load(ckpt_path, map_location=device)

    K = ckpt.get("K", 3)
    backbone_request = ckpt.get("backbone_request", "i3d")
    if backbone_request == "auto":
        backbone_request = "i3d"

    i3d_ckpt = ckpt.get("i3d_ckpt", "MTL-AQA/rgb_i3d_pretrained.pt")
    if not os.path.isabs(i3d_ckpt):
        i3d_ckpt = os.path.join(project_root, i3d_ckpt)

    num_bins = ckpt.get("num_bins", 101)

    model = ExplainableMUSDLStageAQA(
        backbone_name=backbone_request,
        feat_dim=512,
        hidden=384,
        num_judges=7,
        num_bins=num_bins,
        K=K,
        pretrained=True,
        dropout=0.2,
        min_seg_len=2,
        smooth_ks=5,
        score_min=0.0,
        score_max=10.0,
        i3d_ckpt=i3d_ckpt,
    ).to(device)

    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    _model = model
    _device = device
    _ckpt_cache = ckpt
    return _model, _device, _ckpt_cache


def load_frames_from_dir(frame_dir, T_out=96, img_size=224):
    """
    将任意抽帧目录统一采样到模型输入长度 T_out。
    这一步用于把不同长度的视频帧序列适配到模型需要的输入长度。
    """
    names = sorted([
        x for x in os.listdir(frame_dir)
        if x.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    if len(names) == 0:
        raise RuntimeError(f"没有找到图像帧: {frame_dir}")

    if len(names) >= T_out:
        idx = np.linspace(0, len(names) - 1, T_out).astype(np.int64).tolist()
    else:
        idx = list(range(len(names))) + [len(names) - 1] * (T_out - len(names))

    frames = []
    sampled_paths = []

    for k in idx:
        fp = os.path.join(frame_dir, names[k])
        sampled_paths.append(fp)

        img = Image.open(fp).convert("RGB").resize((img_size, img_size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = arr * 2.0 - 1.0
        arr = np.transpose(arr, (2, 0, 1))
        frames.append(arr)

    x = np.stack(frames, axis=0)              # [T, C, H, W]
    x = np.transpose(x, (1, 0, 2, 3))        # [C, T, H, W]
    x = x.astype(np.float32)

    return torch.from_numpy(x), sampled_paths


def save_attention_plot(attn_values, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(8, 3))
    plt.plot(attn_values)
    plt.title("Temporal Attention")
    plt.xlabel("Time Index")
    plt.ylabel("Attention Weight")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def map_feature_index_to_sampled_index(feature_idx, feature_len, sampled_len):
    """
    将模型特征序列上的索引映射回实际采样帧索引。

    重要说明：
    keyframe_indices 不是原始图片序列 sampled_paths 的索引，
    而是模型内部特征时间维上的索引。
    例如：
        sampled_paths 可能有 96 或 103 帧；
        但是 I3D 输出后的 temporal_gate 可能只有 12 或 13 个时间位置。
    因此不能直接 sampled_paths[keyframe_idx]，
    必须先按比例映射。
    """
    if sampled_len <= 0:
        return 0

    if feature_len <= 1:
        return 0

    feature_idx = int(feature_idx)
    feature_idx = max(0, min(feature_idx, feature_len - 1))

    mapped_idx = round(feature_idx * (sampled_len - 1) / (feature_len - 1))
    mapped_idx = max(0, min(mapped_idx, sampled_len - 1))

    return mapped_idx


def build_keyframe_mapping(sampled_paths, raw_keyframe_indices, temporal_gate):
    """
    根据模型输出的关键帧索引，生成映射后的真实采样帧索引和图片路径。
    """
    sampled_len = len(sampled_paths)
    feature_len = len(temporal_gate)

    mapped_indices = []
    mapped_paths = []

    for idx in raw_keyframe_indices:
        mapped_idx = map_feature_index_to_sampled_index(
            feature_idx=idx,
            feature_len=feature_len,
            sampled_len=sampled_len
        )

        mapped_indices.append(mapped_idx)

        if sampled_len > 0:
            mapped_paths.append(sampled_paths[mapped_idx])
        else:
            mapped_paths.append("")

    return mapped_indices, mapped_paths


def export_keyframes(sampled_paths, keyframe_indices, temporal_gate, save_dir):
    """
    导出关键帧图片。

    修正点：
    原来的代码直接用 keyframe_indices 去索引 sampled_paths，
    这是不准确的。
    现在先把模型特征时间维索引映射回采样帧索引，再复制图片。
    """
    os.makedirs(save_dir, exist_ok=True)

    mapped_indices, mapped_paths = build_keyframe_mapping(
        sampled_paths=sampled_paths,
        raw_keyframe_indices=keyframe_indices,
        temporal_gate=temporal_gate
    )

    output_paths = []

    for i, src in enumerate(mapped_paths):
        if not src:
            output_paths.append("")
            continue

        ext = os.path.splitext(src)[1].lower() or ".jpg"
        dst = os.path.join(save_dir, f"stage_{i + 1}{ext}")
        shutil.copy2(src, dst)
        output_paths.append(dst)

    return output_paths, mapped_indices


def infer_one_sample(
    frame_dir,
    dd=3.0,
    ckpt_path="runs/stage3_musdl_auto/best.pt",
    project_root=None,
    save_keyframe_dir=None,
    save_plot_path=None,
):
    model, device, ckpt = load_model_once(
        ckpt_path=ckpt_path,
        project_root=project_root,
    )

    T_out = ckpt.get("T_out", 96)
    img_size = ckpt.get("img_size", 224)

    x, sampled_paths = load_frames_from_dir(
        frame_dir,
        T_out=T_out,
        img_size=img_size
    )

    x = x.unsqueeze(0).to(device)  # [1, C, T, H, W]
    dd_t = torch.tensor([dd], dtype=torch.float32, device=device)

    with torch.no_grad():
        out = model(x, dd_t)

    pred_final_raw = float(out["pred_final_raw"][0].item())
    pred_judge_raw = out["pred_judge_raw"][0].detach().cpu().numpy().tolist()
    stage_score_raw = out["stage_score_raw"][0].detach().cpu().numpy().tolist()
    worst_stage = int(out["worst_stage"][0].item())
    raw_keyframe_indices = out["keyframe_indices"][0].detach().cpu().numpy().tolist()
    uncertainty = float(out["uncertainty"][0].item())
    temporal_gate = out["temporal_gate"][0, :, 0].detach().cpu().numpy().tolist()

    # ==============================
    # 修正关键帧索引映射
    # ==============================
    # raw_keyframe_indices 是模型特征时间维上的索引。
    # sampled_paths 是实际输入模型的采样帧路径。
    # 二者时间长度通常不同，所以必须映射。
    if save_keyframe_dir is not None:
        keyframe_paths, mapped_keyframe_indices = export_keyframes(
            sampled_paths=sampled_paths,
            keyframe_indices=raw_keyframe_indices,
            temporal_gate=temporal_gate,
            save_dir=save_keyframe_dir
        )
    else:
        mapped_keyframe_indices, keyframe_paths = build_keyframe_mapping(
            sampled_paths=sampled_paths,
            raw_keyframe_indices=raw_keyframe_indices,
            temporal_gate=temporal_gate
        )

    if save_plot_path is not None:
        save_attention_plot(temporal_gate, save_plot_path)

    stage_names = ["起跳阶段", "空中阶段", "入水阶段"]
    worst_stage_name = (
        stage_names[worst_stage]
        if 0 <= worst_stage < len(stage_names)
        else f"第{worst_stage + 1}阶段"
    )

    keyframe_info = []
    for i in range(len(raw_keyframe_indices)):
        keyframe_info.append({
            "stage": stage_names[i] if i < len(stage_names) else f"第{i + 1}阶段",
            "raw_feature_index": int(raw_keyframe_indices[i]),
            "mapped_frame_index": int(mapped_keyframe_indices[i]),
            "path": keyframe_paths[i] if i < len(keyframe_paths) else "",
        })

    print("========== Keyframe Debug ==========")
    print("[DEBUG] frame_dir:", frame_dir)
    print("[DEBUG] checkpoint T_out:", T_out)
    print("[DEBUG] sampled_paths length:", len(sampled_paths))
    print("[DEBUG] temporal_gate length:", len(temporal_gate))
    print("[DEBUG] raw keyframe indices:", raw_keyframe_indices)
    print("[DEBUG] mapped keyframe indices:", mapped_keyframe_indices)
    print("[DEBUG] keyframe paths:", keyframe_paths)
    print("====================================")

    result = {
        "final_score": pred_final_raw,
        "judge_scores": pred_judge_raw,
        "stage_scores": stage_score_raw,
        "worst_stage": worst_stage,
        "worst_stage_name": worst_stage_name,

        # 原始关键帧索引：模型特征时间维上的索引
        "raw_keyframe_indices": raw_keyframe_indices,

        # 映射后的关键帧索引：对应 sampled_paths 里的真实采样帧位置
        "mapped_keyframe_indices": mapped_keyframe_indices,

        # 为了兼容你原来 app.py / result.html 里可能还在用 keyframe_indices，
        # 这里保留 keyframe_indices，但改成更适合前端理解的映射后索引。
        "keyframe_indices": mapped_keyframe_indices,

        # 前端展示或后续调试使用的关键帧路径
        "keyframe_paths": keyframe_paths,

        # 更详细的关键帧信息
        "keyframe_info": keyframe_info,

        "uncertainty": uncertainty,
        "temporal_gate": temporal_gate,
        "stage_names": stage_names,

        # 调试信息
        "sampled_frame_count": len(sampled_paths),
        "feature_time_count": len(temporal_gate),
        "T_out": T_out,
    }

    return result