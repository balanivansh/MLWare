from __future__ import annotations

import torch
import torch.nn as nn
import timm


class FrameScorer(nn.Module):
    """
    Produces a scalar score per frame; sorting by score gives predicted chronology.
    Trained with pairwise logistic ranking loss on score differences.
    """

    def __init__(self, backbone: str = "resnet18", pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,  # feature extractor
            global_pool="avg",
        )
        feat_dim = self.backbone.num_features
        
        # Beginner comment: We add a TransformerEncoder here. 
        # Instead of looking at each frame in complete isolation, the model will look at 
        # all frames together to understand the chronological flow.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feat_dim, 
            nhead=8, 
            dim_feedforward=2048, 
            dropout=0.1, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)
        
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Beginner comment: x shape is (Batch, Frames, Channels, Height, Width)
        # We need to flatten it to pass through the ResNet backbone, then reshape it back.
        bsz, k, c, h, w = x.shape
        x_flat = x.view(bsz * k, c, h, w)
        
        feats_flat = self.backbone(x_flat)  # (Batch*Frames, Feature_Dim)
        feats = feats_flat.view(bsz, k, -1)   # Back to (Batch, Frames, Feature_Dim)
        
        # Beginner comment: Pass features through the Transformer so each frame can "see" the others.
        # This helps the model to comparatively assign higher scores to later frames.
        encoded_feats = self.transformer(feats)  # (Batch, Frames, Feature_Dim)
        
        score = self.head(encoded_feats).squeeze(-1)  # (Batch, Frames)
        return score


def pairwise_logistic_loss(scores: torch.Tensor, i: torch.Tensor, j: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    scores: (N,) scores for frames in a single video
    i, j: (P,) index tensors into scores
    y: (P,) in {0,1} where y=1 means i is earlier than j

    We want: if i earlier => score_i < score_j
    """
    s_i = scores[i]
    s_j = scores[j]
    # log(1 + exp( (s_i - s_j) )) for y=1
    # and log(1 + exp( (s_j - s_i) )) for y=0
    diff = s_i - s_j
    loss_pos = torch.nn.functional.softplus(diff)  # y=1
    loss_neg = torch.nn.functional.softplus(-diff)  # y=0
    return torch.where(y > 0.5, loss_pos, loss_neg).mean()

