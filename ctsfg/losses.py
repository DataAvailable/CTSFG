"""Supervised contrastive loss on the normalized fused representation
(Eq. 5, Algorithm 2) and the joint objective (Eq. 9)."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def supervised_contrastive_loss(features: torch.Tensor, labels: torch.Tensor,
                                temperature: float = 0.1, eps: float = 1e-8) -> torch.Tensor:
    if features.shape[0] < 2:
        return features.new_zeros(())
    z = F.normalize(features, dim=1, eps=eps)
    sim = z @ z.t() / temperature
    n = sim.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=sim.device)
    # Mask self-comparisons in the denominator (paper: A(i) excludes i).
    sim_masked = sim.masked_fill(eye, float("-inf"))
    log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)
    labels = labels.view(-1, 1)
    pos = (labels == labels.t()) & ~eye
    pos_count = pos.sum(dim=1).clamp_min(1)
    loss = -(log_prob.masked_fill(~pos, 0.0).sum(dim=1) / pos_count)
    # Anchors without positives do not contribute (paired sampling avoids this).
    valid = pos.any(dim=1)
    if valid.any():
        return loss[valid].mean()
    return features.new_zeros(())


def joint_loss(outputs: Dict[str, torch.Tensor], labels: torch.Tensor,
               beta: float, gamma: float, temperature: float,
               use_scl: bool = True) -> Dict[str, torch.Tensor]:
    logits = outputs["logits"]
    ce = F.cross_entropy(logits, labels)
    scl = supervised_contrastive_loss(outputs["fused"], labels, temperature) \
        if use_scl else logits.new_zeros(())
    # Eq. 7 regularises every reduced feature vector; the mean keeps the term
    # scale independent of batch size.
    reg = (outputs["reduced"] ** 2).sum(dim=1).mean() if "reduced" in outputs \
        else logits.new_zeros(())
    total = ce + beta * scl + gamma * reg
    return {"loss": total, "ce": ce.detach(), "scl": scl.detach(), "reg": reg.detach()}
