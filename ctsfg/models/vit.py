"""TSF-ViT: time-series flow Vision Transformer for dynamic deformation.

Each of the T selected 64x64 wrinkle patches is linearly embedded into one
token.  A learnable [CLS] token and learnable 1-D positional embeddings form a
17 x d token array.  The final-layer [CLS] embedding is F_dynamic
(paper Sec. II-B, Fig. 3, Table IX).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), dropout)

    def forward(self, x):
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x


class TSFViT(nn.Module):
    def __init__(self, patch_size: int = 64, in_ch: int = 1, hidden_dim: int = 768,
                 depth: int = 2, heads: int = 8, mlp_ratio: float = 4.0,
                 dropout: float = 0.4, seq_len: int = 16):
        super().__init__()
        self.patch_size = patch_size
        self.seq_len = seq_len
        self.patch_embed = nn.Linear(in_ch * patch_size * patch_size, hidden_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len + 1, hidden_dim))
        self.blocks = nn.ModuleList([
            Block(hidden_dim, heads, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, patches: torch.Tensor, return_tokens: bool = False):
        # patches: B x T x 1 x P x P
        b, t = patches.shape[:2]
        x = patches.flatten(2)
        x = self.patch_embed(x)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed[:, : x.shape[1]]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        cls_out = x[:, 0]
        if return_tokens:
            return cls_out, x[:, 1:]
        return cls_out
