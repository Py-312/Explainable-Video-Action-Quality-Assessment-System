import os
import torch
import torch.nn as nn


try:
    from .i3d import InceptionI3d
except Exception:
    InceptionI3d = None


def _load_i3d_pretrained(model: nn.Module, ckpt_path: str):
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"I3D checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    else:
        state = ckpt

    new_state = {}
    skipped = []

    for k, v in state.items():
        nk = k
        # remove possible prefixes
        if nk.startswith("module."):
            nk = nk[len("module."):]
        if nk.startswith("backbone."):
            nk = nk[len("backbone."):]
            
        # add end_points prefix if missing
        if not nk.startswith("end_points") and not nk.startswith("logits"):
            nk = "end_points." + nk
        # skip classifier head
        if nk.startswith("logits"):
            skipped.append(nk)
            continue
            
        new_state[nk] = v

    msg = model.load_state_dict(new_state, strict=False)
    print("[I3D] checkpoint loaded:", ckpt_path)
    print("[I3D] skipped classifier keys:", skipped[:10])
    print("[I3D] missing keys:", msg.missing_keys[:20])
    print("[I3D] unexpected keys:", msg.unexpected_keys[:20])


def _build_i3d(pretrained=True, i3d_ckpt="MTL-AQA/rgb_i3d_pretrained.pt"):
    if InceptionI3d is None:
        raise ImportError("aqa.models.i3d.InceptionI3d not found.")

    model = InceptionI3d(
        num_classes=400,
        in_channels=3,
        final_endpoint="Logits",
    )

    if pretrained:
        _load_i3d_pretrained(model, i3d_ckpt)

    return model, 1024


class VideoBackbone(nn.Module):
    """
    仅使用 I3D
    输出全局视频特征 [B, D]
    """
    def __init__(
        self,
        name="i3d",
        pretrained=True,
        out_dim=512,
        i3d_ckpt="MTL-AQA/rgb_i3d_pretrained.pt",
    ):
        super().__init__()

        if name != "i3d":
            raise ValueError(f"VideoBackbone only supports 'i3d', got: {name}")

        self.requested_name = "i3d"
        self.actual_name = "i3d"

        self.feature, base_dim = _build_i3d(
            pretrained=pretrained,
            i3d_ckpt=i3d_ckpt,
        )
        print("[Backbone] using I3D only")

        self.base_dim = base_dim
        self.out_dim = out_dim
        self.proj = nn.Linear(base_dim, out_dim) if base_dim != out_dim else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,C,T,H,W]
        feat = self.feature.extract_features(x)   # [B,1024,T',H',W']
        feat = feat.mean(dim=[2, 3, 4])           # [B,1024]

        if self.proj is not None:
            feat = self.proj(feat)
        return feat


class TemporalVideoBackbone(nn.Module):
    """
    仅使用 I3D
    输出时序特征 [B, T', D]
    """
    def __init__(
        self,
        name="i3d",
        pretrained=True,
        out_dim=512,
        i3d_ckpt="MTL-AQA/rgb_i3d_pretrained.pt",
    ):
        super().__init__()

        if name != "i3d":
            raise ValueError(f"TemporalVideoBackbone only supports 'i3d', got: {name}")

        self.requested_name = "i3d"
        self.actual_name = "i3d"

        self.feature, base_dim = _build_i3d(
            pretrained=pretrained,
            i3d_ckpt=i3d_ckpt,
        )
        print("[TemporalBackbone] using I3D only")

        self.base_dim = base_dim
        self.out_dim = out_dim
        self.proj = nn.Linear(base_dim, out_dim) if base_dim != out_dim else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,C,T,H,W]
        y = self.feature.extract_features(x)      # [B,1024,T',H',W']
        y = y.mean(dim=[3, 4])                    # [B,1024,T']
        y = y.transpose(1, 2).contiguous()        # [B,T',1024]

        if self.proj is not None:
            y = self.proj(y)
        return y


class TemporalFeatureEnhancer(nn.Module):
    """
    升级版特征增强模块：
    1. 原有局部多尺度卷积增强
    2. 通道注意力（SE）
    3. 新增时序自注意力（MultiheadAttention）
    4. FFN 前馈网络
    5. 时间门控 temporal_gate，便于解释关键时刻
    """
    def __init__(self, dim=512, dropout=0.1, num_heads=4):
        super().__init__()

        # 局部多尺度卷积分支
        self.dw3 = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.dw5 = nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.pw = nn.Conv1d(dim * 2, dim, kernel_size=1)

        # 通道注意力
        hidden = max(dim // 4, 16)
        self.se_fc1 = nn.Linear(dim, hidden)
        self.se_fc2 = nn.Linear(hidden, dim)

        # 时序自注意力
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

        # 时间注意力门控，输出 [B,T,1]
        self.temporal_gate = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 2, 1),
            nn.Sigmoid(),
        )

        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

    def forward(self, x, return_attn=False):
        # x: [B,T,D]
        if x.ndim != 3:
            raise ValueError(f"TemporalFeatureEnhancer expects [B,T,D], got {tuple(x.shape)}")

        # A. 局部多尺度卷积增强
        y = x.transpose(1, 2)              # [B,D,T]
        y3 = self.dw3(y)
        y5 = self.dw5(y)
        y = torch.cat([y3, y5], dim=1)
        y = self.pw(y).transpose(1, 2)     # [B,T,D]

        # B. 通道注意力
        w = y.mean(dim=1)                  # [B,D]
        w = torch.relu(self.se_fc1(w))
        w = torch.sigmoid(self.se_fc2(w)).unsqueeze(1)   # [B,1,D]
        y = y * w

        # 第一层残差
        y = self.norm1(x + self.dropout(y))

        # C. 时序自注意力
        attn_out, attn_weights = self.attn(y, y, y)      # [B,T,D], [B,T,T]
        y = self.norm2(y + self.dropout(attn_out))

        # D. FFN
        ffn_out = self.ffn(y)
        y = self.norm3(y + self.dropout(ffn_out))

        # E. 时间门控
        gate = self.temporal_gate(y)       # [B,T,1]
        y = y * gate + y

        if return_attn:
            return y, gate, attn_weights
        return y