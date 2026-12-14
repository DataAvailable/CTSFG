"""Clip-level dataset for CTSFG.

A *clip* contains T=16 frames sampled every r=2 source frames.  Consecutive
clips advance by h=8 source frames, so two windows share 12 sampled frames
(paper Sec. II-B, Table IX).  Splits are made at the source-video level.
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import DataConfig, VariantConfig
from .preprocess import crop_and_resize, extract_dynamic_patch, gabor_enhance, mask_to_bbox


@dataclass
class ClipRecord:
    clip_id: int
    video_id: str
    path: str
    class_id: int
    class_name: str
    wind: int
    specimen: int
    start: int
    appearance_id: int = -1
    stiffness_level: int = -1
    index_in_video: int = 0


class VideoStore:
    """Small LRU cache for compressed video archives."""

    def __init__(self, root: str | Path, maxsize: int = 96):
        self.root = Path(root)
        self.maxsize = maxsize
        self._cache: "OrderedDict[str, Dict[str, np.ndarray]]" = OrderedDict()

    def get(self, rel_path: str) -> Dict[str, np.ndarray]:
        if rel_path in self._cache:
            self._cache.move_to_end(rel_path)
            return self._cache[rel_path]
        with np.load(self.root / rel_path) as data:
            item = {
                "frames": data["frames"],
                "fabric_mask": data["fabric_mask"],
                "roi_mask": data["roi_mask"],
            }
        self._cache[rel_path] = item
        if len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)
        return item


def load_manifest(root: str | Path, manifest_name: str = "manifest.json") -> Dict:
    with open(Path(root) / manifest_name, "r", encoding="utf-8") as f:
        return json.load(f)


def build_clip_records(manifest: Dict, cfg: DataConfig) -> List[ClipRecord]:
    span = (cfg.clip_frames - 1) * cfg.sample_interval + 1
    records: List[ClipRecord] = []
    for video in manifest["videos"]:
        num_frames = int(video["num_frames"])
        if span > num_frames:
            continue
        starts = list(range(0, num_frames - span + 1, cfg.window_stride))
        if cfg.max_clips_per_video > 0:
            starts = starts[: cfg.max_clips_per_video]
        for start in starts:
            records.append(ClipRecord(
                clip_id=len(records),
                video_id=video["video_id"],
                path=video["path"],
                class_id=int(video["class_id"]),
                class_name=video.get("class_name", str(video["class_id"])),
                wind=int(video["wind"]),
                specimen=int(video.get("specimen", 0)),
                start=int(start),
                appearance_id=int(video.get("appearance_id", -1)),
                stiffness_level=int(video.get("stiffness_level", -1)),
            ))
    return records


def select_records(records: Sequence[ClipRecord], winds: Optional[Sequence[int]] = None,
                   specimens: Optional[Sequence[int]] = None) -> List[ClipRecord]:
    out = list(records)
    if winds is not None:
        out = [r for r in out if r.wind in winds]
    if specimens is not None:
        out = [r for r in out if r.specimen in specimens]
    return out


class SegmentationCache:
    """Caches U-Net masks per source video (a stand-in for the paper's
    pretrained U-Net background remover)."""

    def __init__(self, segment_fn: Callable[[np.ndarray], np.ndarray]):
        self.segment_fn = segment_fn
        self._cache: Dict[str, np.ndarray] = {}

    def get(self, video_id: str, frames: np.ndarray) -> np.ndarray:
        if video_id not in self._cache:
            self._cache[video_id] = self.segment_fn(frames)
        return self._cache[video_id]


def _stable_rng(*parts) -> np.random.Generator:
    payload = "|".join(str(p) for p in parts).encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


class ClipDataset(Dataset):
    def __init__(self, records: Sequence[ClipRecord], root: str | Path,
                 data_cfg: DataConfig, variant: VariantConfig,
                 store: Optional[VideoStore] = None,
                 segmentation: Optional[SegmentationCache] = None,
                 use_cache: bool = True):
        self.records = list(records)
        self.root = Path(root)
        self.cfg = data_cfg
        self.variant = variant
        self.store = store or VideoStore(root)
        self.segmentation = segmentation
        self.use_cache = use_cache
        self._cache: "OrderedDict[tuple, Dict[str, torch.Tensor]]" = OrderedDict()
        self.static_offset = data_cfg.clip_frames // 2 - 1  # one-based frame 8 -> index 7

    def __len__(self) -> int:
        return len(self.records)

    # ------------------------------------------------------------------
    def _cache_key(self, rec: ClipRecord) -> tuple:
        return (
            rec.clip_id,
            self.variant.block,
            self.variant.order,
            self.variant.dynamic_input,
            self.cfg.static_size,
            self.cfg.patch_size,
            self.cfg.roi_size,
            self.cfg.gabor,
            self.cfg.seg_mode,
        )

    def _dynamic_indices(self, rec: ClipRecord, video: Dict[str, np.ndarray]) -> List[int]:
        t = self.cfg.clip_frames
        r = self.cfg.sample_interval
        base = [rec.start + i * r for i in range(t)]
        center = base[self.static_offset]
        if self.variant.order == "ordered":
            return base
        if self.variant.order == "repeated":
            return [center] * t
        if self.variant.order == "shuffled":
            rng = _stable_rng("shuffle", rec.video_id, rec.start, self.cfg.clip_frames)
            perm = rng.permutation(t)
            return [base[i] for i in perm]
        raise ValueError(f"Unknown order {self.variant.order!r}")

    def _static_frame(self, rec: ClipRecord) -> int:
        return rec.start + self.static_offset * self.cfg.sample_interval

    def _fabric_mask(self, rec: ClipRecord, video: Dict[str, np.ndarray], static_idx: int):
        if self.segmentation is not None and self.cfg.seg_mode == "unet":
            masks = self.segmentation.get(rec.video_id, video["frames"])
            mask = masks[static_idx]
            if mask_to_bbox(mask, 0.0) is not None and mask.sum() > 64:
                return mask
        return video["fabric_mask"]

    def __getitem__(self, index: int):
        rec = self.records[index]
        key = self._cache_key(rec)
        if self.use_cache and key in self._cache:
            self._cache.move_to_end(key)
            item = dict(self._cache[key])
            item["label"] = torch.tensor(rec.class_id, dtype=torch.long)
            item["clip_index"] = torch.tensor(index, dtype=torch.long)
            return item
        item = self._build(rec)
        if self.use_cache:
            self._cache[key] = {k: v for k, v in item.items()
                                if k not in {"label", "clip_index"}}
            if len(self._cache) > 512:
                self._cache.popitem(last=False)
        item["label"] = torch.tensor(rec.class_id, dtype=torch.long)
        item["clip_index"] = torch.tensor(index, dtype=torch.long)
        return item

    def _build(self, rec: ClipRecord) -> Dict[str, torch.Tensor]:
        video = self.store.get(rec.path)
        frames = video["frames"]
        static_idx = self._static_frame(rec)
        static_rgb = frames[static_idx]
        fabric_mask = self._fabric_mask(rec, video, static_idx)
        box = mask_to_bbox(fabric_mask, margin_ratio=0.04)
        if box is None:
            box = mask_to_bbox(video["fabric_mask"], margin_ratio=0.04)
        if box is None:
            h, w = static_rgb.shape[:2]
            box = (0, 0, w, h)
        static = crop_and_resize(static_rgb, box, self.cfg.static_size)
        if self.cfg.gabor:
            static = gabor_enhance(static)
        static_t = torch.from_numpy(static.astype(np.float32) / 255.0).permute(2, 0, 1)
        static_t = (static_t - 0.5) / 0.5

        idxs = self._dynamic_indices(rec, video)
        patches = []
        for pos, frame_idx in enumerate(idxs):
            rng = _stable_rng("block", rec.video_id, rec.start, frame_idx)
            patch = extract_dynamic_patch(
                frames[frame_idx], video["roi_mask"],
                self.cfg.roi_size, self.cfg.patch_size,
                self.variant.block, rng, self.variant.dynamic_input,
            )
            patches.append(patch)
        dyn = np.stack(patches, axis=0)[:, None, :, :]  # T x 1 x P x P
        dyn_t = torch.from_numpy(dyn).float()
        if self.cfg.dynamic_norm == "clip":
            # Per-example normalisation removes colour luminance and global
            # illumination, leaving temporal deformation contrast (paper:
            # per-example normalisation does not fit test-set statistics).
            dyn_t = (dyn_t - dyn_t.mean()) / dyn_t.std().clamp_min(1e-5)
        else:
            dyn_t = (dyn_t - 0.5) / 0.5
        return {"static": static_t, "dynamic": dyn_t}


def collate_clips(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key in ("static", "dynamic", "label", "clip_index"):
        out[key] = torch.stack([b[key] for b in batch], dim=0)
    return out


def dataset_for_records(records: Sequence[ClipRecord], cfg: DataConfig,
                        variant: VariantConfig, segmentation=None,
                        store: Optional[VideoStore] = None) -> ClipDataset:
    return ClipDataset(records, cfg.root, cfg, variant, store=store,
                       segmentation=segmentation, use_cache=True)
