"""PCA dimensionality reduction (Eq. 6) and the two-layer MLP classifier
(Eq. 8).  PCA is fitted once, after representation warm-up, and then held
fixed; the fixed linear map still passes gradients to the encoders."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class TorchPCA:
    def __init__(self, max_components: int = 512, eps: float = 1e-8):
        self.max_components = max_components
        self.eps = eps
        self.mean: Optional[torch.Tensor] = None
        self.components: Optional[torch.Tensor] = None
        self.explained_variance: Optional[torch.Tensor] = None
        self.n_samples = 0
        self.input_dim = 0

    @torch.no_grad()
    def fit(self, features: torch.Tensor) -> "TorchPCA":
        if features.ndim != 2:
            raise ValueError("features must be [N, d]")
        x = features.detach().float().cpu()
        n, d = x.shape
        self.n_samples, self.input_dim = n, d
        self.mean = x.mean(dim=0)
        xc = x - self.mean
        # SVD of the centred matrix; rows >= cols is the common case here.
        if n >= d:
            cov = xc.T @ xc / max(1, n - 1)
            eigvals, eigvecs = torch.linalg.eigh(cov)
            order = torch.argsort(eigvals, descending=True)
            eigvals = eigvals[order].clamp_min(0)
            eigvecs = eigvecs[:, order]
            max_rank = int((eigvals > self.eps).sum().item())
            k = min(self.max_components, d, max(1, max_rank))
            self.components = eigvecs[:, :k].contiguous()
            self.explained_variance = eigvals[:k]
        else:
            _, s, vh = torch.linalg.svd(xc, full_matrices=False)
            max_rank = int((s > self.eps).sum().item())
            k = min(self.max_components, d, max(1, max_rank), n - 1)
            self.components = vh[:k].T.contiguous()
            self.explained_variance = (s[:k] ** 2) / max(1, n - 1)
        return self

    def transform(self, features: torch.Tensor) -> torch.Tensor:
        if self.components is None or self.mean is None:
            raise RuntimeError("PCA has not been fitted")
        mean = self.mean.to(features.device, dtype=features.dtype)
        comp = self.components.to(features.device, dtype=features.dtype)
        return (features - mean) @ comp

    @property
    def n_components(self) -> int:
        return 0 if self.components is None else int(self.components.shape[1])

    def state_dict(self) -> dict:
        return {
            "mean": self.mean,
            "components": self.components,
            "explained_variance": self.explained_variance,
            "n_samples": self.n_samples,
            "input_dim": self.input_dim,
        }

    def load_state_dict(self, state: dict) -> "TorchPCA":
        self.mean = state["mean"].float()
        self.components = state["components"].float()
        self.explained_variance = state.get("explained_variance")
        self.n_samples = int(state.get("n_samples", 0))
        self.input_dim = int(state.get("input_dim", self.components.shape[0]))
        return self


class PCAMLP(nn.Module):
    """Eq. 6 projection followed by the Eq. 8 two-layer classifier."""

    def __init__(self, input_dim: int, pca_dim: int, hidden: int, num_classes: int,
                 dropout: float = 0.4):
        super().__init__()
        self.pca = TorchPCA(max_components=pca_dim)
        self.classifier = nn.Sequential(
            nn.Linear(pca_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def fit_pca(self, features: torch.Tensor) -> int:
        self.pca.fit(features)
        k = self.pca.n_components
        if k != self.classifier[0].in_features:
            # The feasible rank can be below the requested dimension.
            self.classifier[0] = nn.Linear(k, self.classifier[0].out_features)
        return k

    def transform(self, fused: torch.Tensor) -> torch.Tensor:
        return self.pca.transform(fused)

    def forward(self, fused: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        reduced = self.transform(fused)
        return self.classifier(reduced), reduced
