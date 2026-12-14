"""Paired batch sampling (paper Sec. II-C.2).

Each batch contains n pairs of clips that share a fabric label but are
different temporal sequences.  Pairs are ordered as [a_1..a_n, b_1..b_n] so
that sample i and i+n form a pair.
"""
from __future__ import annotations

from typing import Dict, Iterator, List, Sequence

import numpy as np
from torch.utils.data import Sampler


class PairBatchSampler(Sampler[List[int]]):
    def __init__(self, labels: Sequence[int], batch_pairs: int,
                 seed: int = 0, num_batches: int | None = None):
        self.labels = np.asarray(labels)
        self.batch_pairs = int(batch_pairs)
        self.seed = int(seed)
        self.epoch = 0
        classes: Dict[int, List[int]] = {}
        for idx, label in enumerate(self.labels):
            classes.setdefault(int(label), []).append(idx)
        self.class_to_indices = {k: np.asarray(v, dtype=np.int64)
                                 for k, v in classes.items() if len(v) >= 2}
        if not self.class_to_indices:
            raise ValueError("Paired sampling requires at least one class with two clips")
        self.classes = np.asarray(sorted(self.class_to_indices.keys()), dtype=np.int64)
        if num_batches is None:
            num_batches = max(1, len(labels) // (2 * self.batch_pairs))
        self.num_batches = int(num_batches)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed * 100003 + self.epoch)
        for _ in range(self.num_batches):
            left: List[int] = []
            right: List[int] = []
            for _ in range(self.batch_pairs):
                cls = int(self.classes[rng.integers(0, len(self.classes))])
                pool = self.class_to_indices[cls]
                pair = rng.choice(pool, size=2, replace=False)
                left.append(int(pair[0]))
                right.append(int(pair[1]))
            yield left + right

    def __len__(self) -> int:
        return self.num_batches
