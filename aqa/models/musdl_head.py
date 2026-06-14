import torch
import torch.nn as nn
import torch.nn.functional as F


class JudgeDistributionHead(nn.Module):
    """
    MUSDL 分布头：
    输入段特征 [B, D]
    输出一个离散分数分布 [B, num_bins]
    """
    def __init__(self, in_dim, num_bins=101, hidden=256, dropout=0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_bins),
        )

    def forward(self, x):
        """
        x: [B, in_dim]
        return:
            logits: [B, num_bins]
            prob:   [B, num_bins]
        """
        logits = self.mlp(x)
        prob = F.softmax(logits, dim=-1)
        return logits, prob