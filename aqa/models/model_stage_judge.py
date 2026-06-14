import torch
import torch.nn as nn

from aqa.models.backbone import TemporalVideoBackbone, TemporalFeatureEnhancer
from aqa.models.procedure_seg import feature_change_boundaries
from aqa.models.musdl_head import JudgeDistributionHead
from aqa.models.fusion_rule import fuse_diving_score


class ExplainableMUSDLStageAQA(nn.Module):
    """
    当前主线模型（分段优化版）：
      输入视频帧序列
      -> 时序 backbone
      -> 注意力增强后的时序特征
      -> 自动分段
      -> 每阶段每裁判 MUSDL 分布预测
      -> 汇总 7 个裁判分
      -> 按跳水规则融合最终分
      -> 输出可解释结果（阶段分、最差阶段、关键帧、不确定性、注意力）

    与原版相比：
      1. 保留 feature_change_boundaries() 的硬分段
      2. 将每段特征聚合由 mean pooling 改为 temporal_gate 加权池化
      3. 关键帧依然由该段内 temporal_gate 最大值决定
    """

    def __init__(
        self,
        backbone_name="i3d",
        feat_dim=512,
        hidden=256,
        num_judges=7,
        num_bins=101,
        K=3,
        pretrained=True,
        dropout=0.2,
        min_seg_len=2,
        smooth_ks=5,
        score_min=0.0,
        score_max=10.0,
        i3d_ckpt="MTL-AQA/rgb_i3d_pretrained.pt",
        num_heads=4,
    ):
        super().__init__()
        self.backbone = TemporalVideoBackbone(
            name=backbone_name,
            pretrained=pretrained,
            out_dim=feat_dim,
            i3d_ckpt=i3d_ckpt,
        )
        self.enhancer = TemporalFeatureEnhancer(
            dim=feat_dim,
            dropout=dropout,
            num_heads=num_heads,
        )

        self.num_judges = num_judges
        self.num_bins = num_bins
        self.K = K
        self.min_seg_len = int(min_seg_len)
        self.smooth_ks = int(smooth_ks)

        self.stage_heads = nn.ModuleList([
            nn.ModuleList([
                JudgeDistributionHead(
                    in_dim=feat_dim,
                    num_bins=num_bins,
                    hidden=hidden,
                    dropout=dropout,
                )
                for _ in range(num_judges)
            ])
            for _ in range(K)
        ])

        bin_values = torch.linspace(score_min, score_max, steps=num_bins)
        self.register_buffer("bin_values", bin_values)

    def distribution_to_score(self, prob: torch.Tensor) -> torch.Tensor:
        """
        prob: [..., num_bins]
        return: [...]
        """
        view_shape = [1] * (prob.ndim - 1) + [-1]
        return (prob * self.bin_values.view(*view_shape)).sum(dim=-1)

    def _gate_weighted_pool(self, seg_feat: torch.Tensor, seg_gate: torch.Tensor) -> torch.Tensor:
        """
        seg_feat: [L, D]
        seg_gate: [L]
        return: [D]

        使用 temporal_gate 做段内加权池化，替代简单 mean pooling。
        """
        if seg_feat.ndim != 2:
            raise ValueError(f"seg_feat must be [L,D], got {tuple(seg_feat.shape)}")
        if seg_gate.ndim != 1:
            raise ValueError(f"seg_gate must be [L], got {tuple(seg_gate.shape)}")

        if seg_feat.size(0) == 1:
            return seg_feat[0]

        # 防止全 0
        w = seg_gate.clamp(min=1e-6)
        w = w / (w.sum() + 1e-6)             # [L]
        pooled = (seg_feat * w.unsqueeze(-1)).sum(dim=0)   # [D]
        return pooled

    def forward(self, x: torch.Tensor, dd: torch.Tensor):
        """
        x:  [B,3,T,H,W]
        dd: [B] or [B,1]

        return: dict
        """
        if dd.ndim == 2 and dd.size(1) == 1:
            dd = dd.squeeze(1)

        # 1) 时序特征
        Fseq = self.backbone(x)                                  # [B,T',D]
        Fseq, temporal_gate, attn_weights = self.enhancer(
            Fseq, return_attn=True
        )                                                        # [B,T',D], [B,T',1], [B,T',T']

        B, Tprime, D = Fseq.shape

        # 2) 自动分段（保留原有硬分段）
        bounds_batch = feature_change_boundaries(
            Fseq,
            K=self.K,
            min_len=self.min_seg_len,
            smooth_ks=self.smooth_ks,
        )

        stage_judge_logits = []
        stage_judge_probs = []
        stage_judge_scores = []
        stage_score_raw = []
        keyframe_indices = []

        # 3) 每阶段预测 7 个裁判的分数分布
        for k in range(self.K):
            feats_k = []
            key_idx_k = []

            for b in range(B):
                s, e = bounds_batch[b][k]
                seg = Fseq[b, s:e, :]                     # [L,D]
                seg_gate = temporal_gate[b, s:e, 0]      # [L]

                # === 改动点：由 mean pooling 改为 gate-weighted pooling ===
                seg_feat = self._gate_weighted_pool(seg, seg_gate)   # [D]
                feats_k.append(seg_feat)

                # 关键帧：该段内部 temporal_gate 最大的位置
                local_idx = int(torch.argmax(seg_gate).item())
                key_idx = s + local_idx
                key_idx_k.append(key_idx)

            feat_k = torch.stack(feats_k, dim=0)  # [B,D]
            key_idx_k = torch.tensor(key_idx_k, device=feat_k.device, dtype=torch.long)

            logits_k = []
            probs_k = []
            scores_k = []

            for j in range(self.num_judges):
                lj, pj = self.stage_heads[k][j](feat_k)         # [B,num_bins], [B,num_bins]
                sj = self.distribution_to_score(pj)             # [B]

                logits_k.append(lj)
                probs_k.append(pj)
                scores_k.append(sj)

            logits_k = torch.stack(logits_k, dim=1)             # [B,7,num_bins]
            probs_k = torch.stack(probs_k, dim=1)               # [B,7,num_bins]
            scores_k = torch.stack(scores_k, dim=1)             # [B,7]

            stage_judge_logits.append(logits_k)
            stage_judge_probs.append(probs_k)
            stage_judge_scores.append(scores_k)

            # 每阶段的阶段分：这里定义为该阶段 7 个裁判分数的均值
            stage_score_k = scores_k.mean(dim=1)                # [B]
            stage_score_raw.append(stage_score_k)

            keyframe_indices.append(key_idx_k)

        stage_judge_logits = torch.stack(stage_judge_logits, dim=1)   # [B,K,7,num_bins]
        stage_judge_probs = torch.stack(stage_judge_probs, dim=1)     # [B,K,7,num_bins]
        stage_judge_scores = torch.stack(stage_judge_scores, dim=1)   # [B,K,7]
        stage_score_raw = torch.stack(stage_score_raw, dim=1)         # [B,K]
        keyframe_indices = torch.stack(keyframe_indices, dim=1)       # [B,K]

        # 4) 汇总 7 个裁判分（跨阶段平均）
        pred_judge_raw = stage_judge_scores.mean(dim=1)               # [B,7]

        # 5) 根据跳水规则融合最终分
        pred_final_raw = fuse_diving_score(pred_judge_raw, dd)        # [B]

        # 6) 最差阶段
        worst_stage = torch.argmin(stage_score_raw, dim=1)            # [B]

        # 7) 简单不确定性：最终 7 个裁判评分的标准差
        uncertainty = pred_judge_raw.std(dim=1)                       # [B]

        return {
            "pred_final_raw": pred_final_raw,         # [B]
            "pred_judge_raw": pred_judge_raw,         # [B,7]
            "stage_score_raw": stage_score_raw,       # [B,K]
            "worst_stage": worst_stage,               # [B]
            "keyframe_indices": keyframe_indices,     # [B,K]
            "temporal_gate": temporal_gate,           # [B,T',1]
            "attn_weights": attn_weights,             # [B,T',T']
            "uncertainty": uncertainty,               # [B]

            # 训练和调试用
            "stage_judge_logits": stage_judge_logits, # [B,K,7,num_bins]
            "stage_judge_probs": stage_judge_probs,   # [B,K,7,num_bins]
            "stage_judge_scores": stage_judge_scores, # [B,K,7]
            "bounds_batch": bounds_batch,             # list[list[(s,e)]]
        }