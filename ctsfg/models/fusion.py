"""Adaptive attention fusion of static and dynamic representations
(Eqs. 1-3)."""
from __future__ import annotations

import torch
import torch.nn as nn


class AttentionFusion(nn.Module):
    def __init__(self, dim: int, static_dim: int | None = None,
                 dynamic_dim: int | None = None, normalize: bool = True):
        super().__init__()
        static_dim = static_dim or dim
        dynamic_dim = dynamic_dim or dim
        self.as_map = nn.Identity() if static_dim == dim else nn.Linear(static_dim, dim)
        self.ad_map = nn.Identity() if dynamic_dim == dim else nn.Linear(dynamic_dim, dim)
        # Layer normalisation keeps the two aligned branches on a comparable
        # scale; without it the attention logits saturate on the branch with
        # the larger feature norm and alpha collapses to 1/0 early in training.
        self.norm_s = nn.LayerNorm(dim) if normalize else nn.Identity()
        self.norm_d = nn.LayerNorm(dim) if normalize else nn.Identity()
        self.att = nn.Linear(2 * dim, 2)
        nn.init.zeros_(self.att.weight)
        nn.init.zeros_(self.att.bias)

    def forward(self, f_static: torch.Tensor, f_dynamic: torch.Tensor):
        fs = self.norm_s(self.as_map(f_static))
        fd = self.norm_d(self.ad_map(f_dynamic))
        logits = self.att(torch.cat([fs, fd], dim=-1))
        alpha = torch.softmax(logits, dim=-1)
        fused = alpha[:, 0:1] * fs + alpha[:, 1:2] * fd
        return fused, alpha, fs, fd


class MeanFusion(nn.Module):
    def __init__(self, dim: int, static_dim: int | None = None,
                 dynamic_dim: int | None = None):
        super().__init__()
        static_dim = static_dim or dim
        dynamic_dim = dynamic_dim or dim
        self.as_map = nn.Identity() if static_dim == dim else nn.Linear(static_dim, dim)
        self.ad_map = nn.Identity() if dynamic_dim == dim else nn.Linear(dynamic_dim, dim)

    def forward(self, f_static: torch.Tensor, f_dynamic: torch.Tensor):
        fs = self.as_map(f_static)
        fd = self.ad_map(f_dynamic)
        fused = 0.5 * (fs + fd)
        alpha = torch.full((fs.shape[0], 2), 0.5, device=fs.device, dtype=fs.dtype)
        return fused, alpha, fs, fd


def build_fusion(kind: str, dim: int, normalize: bool = True) -> nn.Module:
    if kind == "attention":
        return AttentionFusion(dim, normalize=normalize)
    if kind == "mean":
        return MeanFusion(dim)
    raise ValueError(f"Unknown fusion {kind!r}")
