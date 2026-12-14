"""Configuration objects for CTSFG reproduction.

The defaults follow the paper's reported settings.  ``configs/small.yaml``
provides a reduced configuration that is runnable on a CPU-only machine.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class DataConfig:
    root: str = "data/synthetic"
    manifest: str = "manifest.json"
    clip_frames: int = 16          # T sampled frames per clip
    sample_interval: int = 2       # r source frames between sampled frames
    window_stride: int = 8         # h source-frame advance between windows
    frame_size: int = 128          # stored frame resolution
    static_size: int = 224         # CNN input resolution of the static branch
    patch_size: int = 64           # selected wrinkle patch resolution
    roi_size: int = 96             # ROI crop resized before 3x3 partitioning
    num_classes: int = 30
    max_clips_per_video: int = 0   # 0 = no limit
    gabor: bool = True             # Gabor texture enhancement in static branch
    dynamic_norm: str = "clip"     # per-clip standardisation (colour/illum. invariant)
    seg_mode: str = "unet"         # "unet" | "gt"
    seg_checkpoint: str = ""
    cache_dir: str = ""            # real-video clip cache (overrides manifest)

    @property
    def manifest_path(self) -> Path:
        return Path(self.root) / self.manifest


@dataclass
class ModelConfig:
    hidden_dim: int = 768
    static_arch: str = "resnet18"  # "resnet18" | "compact"
    static_width: int = 32
    vit_depth: int = 2
    vit_heads: int = 8
    vit_mlp_ratio: float = 4.0
    dropout: float = 0.4
    fusion: str = "attention"      # "attention" | "mean"
    fusion_norm: bool = True       # LayerNorm on aligned branches before attention
    pca_dim: int = 512
    classifier_hidden: int = 512
    num_classes: int = 30
    branches: str = "both"         # "both" | "static" | "dynamic"
    dynamic_input: str = "selected_patch"  # or "whole_roi"


@dataclass
class TrainConfig:
    epochs: int = 100
    warmup_epochs: int = 30       # epoch after which PCA is fitted (paper: 30)
    batch_pairs: int = 32         # n pairs -> 2n samples per batch
    lr: float = 6e-6
    weight_decay: float = 0.0
    beta: float = 0.5             # SCL weight
    gamma: float = 0.001          # reduced-feature regularisation weight
    att_entropy: float = 0.0      # attention entropy regulariser (small-data stabiliser)
    temperature: float = 0.1
    dropout: float = 0.4
    early_stop_patience: int = 15
    lr_decay: float = 0.5
    lr_decay_every: int = 30
    seed: int = 0
    device: str = "cpu"
    num_threads: int = 4
    refit: bool = True            # refit on train+val after model selection
    save_checkpoint: bool = True
    log_every: int = 1


@dataclass
class VariantConfig:
    name: str = "full"
    block: str = "max_grad"       # max_grad | random | center
    order: str = "ordered"        # ordered | shuffled | repeated
    scl: bool = True
    fusion: str = "attention"     # attention | mean
    branches: str = "both"        # both | static | dynamic
    dynamic_input: str = "selected_patch"  # selected_patch | whole_roi


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    variant: VariantConfig = field(default_factory=VariantConfig)
    folds: list = field(default_factory=lambda: ["F1", "F2", "F3"])
    seeds: list = field(default_factory=lambda: [0])
    output_dir: str = "results"
    probes: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ExperimentConfig":
        raw = copy.deepcopy(raw or {})
        return cls(
            data=DataConfig(**raw.get("data", {})),
            model=ModelConfig(**raw.get("model", {})),
            train=TrainConfig(**raw.get("train", {})),
            variant=VariantConfig(**raw.get("variant", {})),
            folds=raw.get("folds", ["F1", "F2", "F3"]),
            seeds=raw.get("seeds", [0]),
            output_dir=raw.get("output_dir", "results"),
            probes=raw.get("probes", True),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)


FOLD_DEFINITIONS = {
    # name: (inner train wind, inner validation wind, refit winds, test wind)
    "F1": (2, 3, [2, 3], 1),
    "F2": (3, 1, [3, 1], 2),
    "F3": (1, 2, [1, 2], 3),
}


def apply_overrides(cfg: ExperimentConfig, overrides: list[str]) -> ExperimentConfig:
    """Apply CLI overrides of the form section.key=value."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override {item!r}; expected section.key=value")
        key, value = item.split("=", 1)
        parts = key.split(".")
        if len(parts) == 1:
            parts = ["train", parts[0]]
        target = cfg
        for part in parts[:-1]:
            if not hasattr(target, part):
                raise KeyError(f"Unknown config section {part!r}")
            target = getattr(target, part)
        if not hasattr(target, parts[-1]):
            raise KeyError(f"Unknown config key {key!r}")
        current = getattr(target, parts[-1])
        setattr(target, parts[-1], _coerce(value, current))
    return cfg


def _coerce(value: str, current: Any) -> Any:
    if isinstance(current, bool):
        return value.lower() in {"1", "true", "yes", "y"}
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if isinstance(current, list):
        import ast

        return ast.literal_eval(value)
    if current is None:
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                return value
    return type(current)(value)
