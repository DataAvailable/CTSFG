"""CTSFG model: static CNN + TSF-ViT + adaptive fusion + PCA/MLP head."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ..config import ModelConfig
from .classifier import PCAMLP
from .fusion import build_fusion
from .static_encoder import build_static_encoder
from .vit import TSFViT


class CTSFG(nn.Module):
    def __init__(self, cfg: ModelConfig, clip_frames: int = 16, patch_size: int = 64):
        super().__init__()
        self.cfg = cfg
        self.branches = cfg.branches
        dim = cfg.hidden_dim
        self.use_static = cfg.branches in ("both", "static")
        self.use_dynamic = cfg.branches in ("both", "dynamic")
        if self.use_static:
            self.static_encoder = build_static_encoder(
                cfg.static_arch, dim, width=cfg.static_width, dropout=cfg.dropout)
        if self.use_dynamic:
            self.dynamic_encoder = TSFViT(
                patch_size=patch_size, in_ch=1, hidden_dim=dim, depth=cfg.vit_depth,
                heads=cfg.vit_heads, mlp_ratio=cfg.vit_mlp_ratio,
                dropout=cfg.dropout, seq_len=clip_frames)
        if self.use_static and self.use_dynamic:
            self.fusion = build_fusion(cfg.fusion, dim, normalize=cfg.fusion_norm)
        self.classifier = PCAMLP(dim, cfg.pca_dim, cfg.classifier_hidden,
                                 cfg.num_classes, dropout=cfg.dropout)

    # ------------------------------------------------------------------
    def encode(self, static: torch.Tensor, dynamic: torch.Tensor) -> Dict[str, torch.Tensor]:
        fs = self.static_encoder(static) if self.use_static else None
        fd = self.dynamic_encoder(dynamic) if self.use_dynamic else None
        if self.use_static and self.use_dynamic:
            fused, alpha, fs, fd = self.fusion(fs, fd)
        elif self.use_static:
            fused, alpha = fs, torch.zeros(fs.shape[0], 2, device=fs.device)
            alpha[:, 0] = 1.0
        else:
            fused, alpha = fd, torch.zeros(fd.shape[0], 2, device=fd.device)
            alpha[:, 1] = 1.0
        return {"static": fs, "dynamic": fd, "fused": fused, "alpha": alpha}

    def forward(self, static: torch.Tensor, dynamic: torch.Tensor,
                classify: bool = True):
        reps = self.encode(static, dynamic)
        if not classify:
            return reps
        logits, reduced = self.classifier(reps["fused"])
        reps["logits"] = logits
        reps["reduced"] = reduced
        return reps

    # ------------------------------------------------------------------
    def fit_pca(self, train_loader) -> int:
        self.eval()
        features = []
        with torch.no_grad():
            for batch in train_loader:
                reps = self.encode(batch["static"].to(next(self.parameters()).device),
                                   batch["dynamic"].to(next(self.parameters()).device))
                features.append(reps["fused"].cpu())
        feats = torch.cat(features, dim=0)
        k = self.classifier.fit_pca(feats)
        self.train()
        return k

    @property
    def pca_fitted(self) -> bool:
        return self.classifier.pca.components is not None


def build_model(cfg: ModelConfig, clip_frames: int, patch_size: int) -> CTSFG:
    return CTSFG(cfg, clip_frames=clip_frames, patch_size=patch_size)
