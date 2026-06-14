import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


def _load_frame(path, img_size=224, normalize_mode="i3d"):
    img = Image.open(path).convert("RGB")
    if img_size is not None:
        img = img.resize((img_size, img_size))

    arr = np.asarray(img, dtype=np.float32) / 255.0

    # 为 I3D 预训练权重更常见的输入范围
    if normalize_mode == "i3d":
        arr = arr * 2.0 - 1.0
    elif normalize_mode == "zero_one":
        pass
    else:
        raise ValueError(f"Unknown normalize_mode: {normalize_mode}")

    arr = np.transpose(arr, (2, 0, 1))   # [3,H,W]
    return arr


class MTLAQADataset(Dataset):
    def __init__(
        self,
        frames_root,
        ann_path,
        T_out=96,
        img_size=224,
        score_norm=None,
        is_train=True,
        normalize_mode="i3d",
    ):
        super().__init__()
        self.frames_root = frames_root
        self.ann_path = ann_path
        self.T_out = T_out
        self.img_size = img_size
        self.is_train = is_train
        self.normalize_mode = normalize_mode

        self.score_norm = score_norm
        assert self.score_norm is not None, "score_norm for final_score must be provided"

        with open(ann_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def _sample_indices(self, n_frames: int):
        if n_frames <= 0:
            return [0] * self.T_out
        if n_frames >= self.T_out:
            idx = np.linspace(0, n_frames - 1, self.T_out).astype(np.int64).tolist()
        else:
            idx = list(range(n_frames)) + [n_frames - 1] * (self.T_out - n_frames)
        return idx

    def _norm_final(self, final_raw: float):
        mn, mx = float(self.score_norm["min"]), float(self.score_norm["max"])
        if mx <= mn:
            mx = mn + 1.0
        return (final_raw - mn) / (mx - mn)

    def __getitem__(self, i):
        item = self.data[i]

        frame_dir = item.get("frame_dir", str(item.get("video_id", "")))
        full_dir = os.path.join(self.frames_root, frame_dir)

        if not os.path.isdir(full_dir):
            raise FileNotFoundError(f"[MTLAQADataset] frames dir not found: {full_dir}")

        names = sorted([x for x in os.listdir(full_dir) if x.lower().endswith((".jpg", ".png", ".jpeg"))])
        n = len(names)
        if n == 0:
            raise RuntimeError(f"[MTLAQADataset] no frame images in: {full_dir}")

        idx = self._sample_indices(n)
        frames = []
        sampled_paths = []

        for k in idx:
            k = int(np.clip(k, 0, n - 1))
            fp = os.path.join(full_dir, names[k])
            sampled_paths.append(fp)
            arr = _load_frame(fp, img_size=self.img_size, normalize_mode=self.normalize_mode)
            frames.append(arr)

        x = np.stack(frames, axis=0)                     # [T,3,H,W]
        x = np.transpose(x, (1, 0, 2, 3)).astype(np.float32)  # [3,T,H,W]

        judge_scores = np.array(item["judge_scores"], dtype=np.float32)
        dd = np.array(float(item["dd"]), dtype=np.float32)
        final_raw = float(item["final_score"])
        final_norm = np.array(self._norm_final(final_raw), dtype=np.float32)

        meta = {
            "video_id": str(item.get("video_id", "")),
            "action_id": str(item.get("action_id", "")),
            "frame_dir": frame_dir,
            "frames_dir": full_dir,
            "sampled_indices": idx,
            "sampled_paths": sampled_paths,
            "final_raw": final_raw,
            "dd": float(dd),
            "num_frames": int(item.get("num_frames", -1)),
            "fps": int(item.get("fps", -1)),
        }

        return (
            torch.from_numpy(x),                  # [3,T,H,W]
            torch.from_numpy(judge_scores),       # [7]
            torch.from_numpy(dd).view(1),         # [1]
            torch.from_numpy(final_norm).view(1), # [1]
            meta
        )