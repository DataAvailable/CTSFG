"""Real-data pipeline for the MIT material-properties videos.

The public release ships 90 H.264 videos (30 fabrics x 3 wind conditions,
860x852 @ 29.97 fps).  We only fetched a prefix of each MP4 (``mdat`` payload)
because the archive is 13 GB and the server caps throughput.  The ``moov`` box
lives at the end of the file, so OpenCV/PyAV cannot open a prefix directly;
instead we split the length-prefixed NAL units out of ``mdat`` and decode them
with a shared ``avcC`` extradata taken from one complete file.

Preprocessing follows the paper: fabric segmentation -> static crop + Gabor
texture enhancement; grayscale + Gaussian + Laplacian -> wrinkle ROI ->
3x3 max-Sobel block -> 64x64 patch.  Since the paper's manual wrinkle-ROI
annotations are not part of the public release, the ROI is approximated by an
inner crop of the green-screen fabric silhouette.
"""
from __future__ import annotations

import json
import struct
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import DataConfig, VariantConfig
from .dataset import ClipRecord, _stable_rng
from .preprocess import dynamic_gray, gabor_enhance, mask_to_bbox, select_block


# ---------------------------------------------------------------------------
# MP4 prefix decoding
# ---------------------------------------------------------------------------
def _mp4_payload(raw: bytes) -> bytes:
    """Return the bytes of the (possibly truncated) ``mdat`` payload."""
    pos = 0
    while pos + 8 <= len(raw):
        size = struct.unpack_from(">I", raw, pos)[0]
        typ = raw[pos + 4:pos + 8]
        hdr = 8
        if size == 1:
            size = struct.unpack_from(">Q", raw, pos + 8)[0]
            hdr = 16
        elif size == 0:
            size = len(raw) - pos
        if typ == b"mdat":
            return raw[pos + hdr:]
        pos += size
    raise ValueError("mdat box not found in prefix")


def _split_nals(payload: bytes) -> Tuple[List[bytes], int]:
    nals: List[bytes] = []
    pos = 0
    while pos + 4 <= len(payload):
        length = struct.unpack_from(">I", payload, pos)[0]
        if length == 0 or pos + 4 + length > len(payload):
            break
        nals.append(payload[pos + 4:pos + 4 + length])
        pos += 4 + length
    return nals, pos


class _Bits:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def bit(self) -> int:
        value = (self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1
        self.pos += 1
        return value

    def ue(self) -> int:
        zeros = 0
        while self.bit() == 0:
            zeros += 1
        value = 1
        for _ in range(zeros):
            value = (value << 1) | self.bit()
        return value - 1


def _split_aus(payload: bytes) -> Tuple[List[List[bytes]], int]:
    """Group length-prefixed NALs into access units.

    An access unit starts at a VCL NAL whose ``first_mb_in_slice`` is 0 (or at
    a non-VCL delimiter once a picture has VCL data).  ``av.CodecContext.parse``
    does not reliably split these streams on AU boundaries, which leaves the
    first slice of some frames undecoded (green top band).
    """
    nals, used = _split_nals(payload)
    units: List[List[bytes]] = []
    current: List[bytes] = []
    has_vcl = False
    for nal in nals:
        nal_type = nal[0] & 0x1F
        if nal_type in (1, 5):
            if _Bits(nal[1:]).ue() == 0 and has_vcl:
                units.append(current)
                current, has_vcl = [], False
        elif nal_type in (6, 7, 8, 9) and has_vcl:
            units.append(current)
            current, has_vcl = [], False
        current.append(nal)
        if nal_type in (1, 5):
            has_vcl = True
    if current:
        units.append(current)
    return units, used


def decode_prefix(path: str | Path, extradata: bytes) -> Iterator[np.ndarray]:
    """Yield RGB frames from a truncated MP4 prefix."""
    import av

    payload = _mp4_payload(Path(path).read_bytes())
    units, _ = _split_aus(payload)
    cc = av.CodecContext.create("h264", "r")
    cc.extradata = extradata
    for unit in units:
        data = b"".join(struct.pack(">I", len(nal)) + nal for nal in unit)
        try:
            for frame in cc.decode(av.Packet(data)):
                yield frame.to_ndarray(format="rgb24")
        except Exception:
            continue
    for frame in cc.decode(None):
        yield frame.to_ndarray(format="rgb24")


def count_prefix_frames(path: str | Path, extradata: bytes) -> int:
    """Cheap access-unit count (no pixel decoding)."""
    payload = _mp4_payload(Path(path).read_bytes())
    units, _ = _split_aus(payload)
    return len(units)


# ---------------------------------------------------------------------------
# Green-screen fabric segmentation
# ---------------------------------------------------------------------------
def segment_fabric(rgb: np.ndarray, threshold: float = 12.0,
                   scale: int = 2) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    """Segment the fabric against the green screen.

    Uses chroma (Lab a/b) distance so that illumination vignetting on the
    screen does not leak into the mask, keeps the largest component and fills
    interior holes.  Returns the half-resolution mask and a full-resolution
    bounding box.
    """
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    bw = max(4, int(0.04 * small.shape[1]))
    bh = max(4, int(0.04 * small.shape[0]))
    border = np.concatenate([
        lab[:, :bw].reshape(-1, 3),
        lab[:, -bw:].reshape(-1, 3),
        lab[-bh:, :].reshape(-1, 3),
    ])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab[..., 1:] - bg[None, None, 1:], axis=2)
    mask = (dist > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    margin = max(4, int(0.02 * min(mask.shape[:2])))
    mask[:margin] = 0
    mask[-margin:] = 0
    mask[:, :margin] = 0
    mask[:, -margin:] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return mask, None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (labels == idx).astype(np.uint8)

    ff = mask.copy()
    fill = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), np.uint8)
    for seed in ((0, 0), (mask.shape[1] - 1, 0),
                 (0, mask.shape[0] - 1), (mask.shape[1] - 1, mask.shape[0] - 1)):
        if ff[seed[1], seed[0]] == 0:
            cv2.floodFill(ff, fill, seed, 1)
    holes = ((ff == 0) & (mask == 0)).astype(np.uint8)
    mask = mask | holes

    box = mask_to_bbox(mask, margin_ratio=0.0)
    if box is None:
        return mask, None
    x0, y0, x1, y1 = box
    return mask, (x0 * scale, y0 * scale,
                  min(w, x1 * scale), min(h, y1 * scale))


def wrinkle_roi(box: Tuple[int, int, int, int],
                shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """Approximate the paper's manual wrinkle ROI inside the fabric bbox.

    Keeps the central 70% of the width and drops the smooth top drape (top
    25%), which is where the public videos show the dominant wrinkle motion.
    """
    h, w = shape
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    rx0 = int(round(x0 + 0.15 * bw))
    rx1 = int(round(x1 - 0.15 * bw))
    ry0 = int(round(y0 + 0.25 * bh))
    ry1 = int(round(y1 - 0.02 * bh))
    rx0, rx1 = max(0, min(rx0, w - 2)), max(1, min(rx1, w - 1))
    ry0, ry1 = max(0, min(ry0, h - 2)), max(1, min(ry1, h - 1))
    if rx1 - rx0 < 16 or ry1 - ry0 < 16:
        return box
    return rx0, ry0, rx1, ry1


def roi_gray(rgb: np.ndarray, box: Tuple[int, int, int, int],
             roi_size: int) -> np.ndarray:
    x0, y0, x1, y1 = box
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        crop = rgb
    gray = dynamic_gray(crop)
    return cv2.resize(gray, (roi_size, roi_size),
                      interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Cache building
# ---------------------------------------------------------------------------
def build_video_cache(prefix_path: Path, extradata: bytes, video: Dict,
                      data_cfg: DataConfig, out_path: Path) -> Optional[Dict]:
    """Decode one prefix and write a per-video clip cache (``.npz``)."""
    span = (data_cfg.clip_frames - 1) * data_cfg.sample_interval + 1
    n_frames = count_prefix_frames(prefix_path, extradata)
    if n_frames < span:
        print(f"[skip] {video['video_id']}: only {n_frames} frames < span {span}")
        return None
    max_start = n_frames - span
    n_clips = min(data_cfg.max_clips_per_video or 16, max_start + 1)
    starts = np.unique(np.linspace(0, max_start, n_clips).round().astype(int))
    dyn_idx = sorted({int(s + i * data_cfg.sample_interval)
                      for s in starts for i in range(data_cfg.clip_frames)})
    dyn_row = {idx: row for row, idx in enumerate(dyn_idx)}
    dyn = np.zeros((len(dyn_idx), data_cfg.roi_size, data_cfg.roi_size), np.uint8)
    static_raw = np.zeros((len(starts), data_cfg.static_size,
                           data_cfg.static_size, 3), np.uint8)
    static_gabor = np.zeros_like(static_raw)
    boxes: Dict[int, Tuple[int, int, int, int]] = {}

    filled = np.zeros(len(dyn_idx), bool)
    static_done = np.zeros(len(starts), bool)
    static_at = {int(s + (data_cfg.clip_frames // 2 - 1) * data_cfg.sample_interval): k
                 for k, s in enumerate(starts)}

    ref_box = None
    for rgb in decode_prefix(prefix_path, extradata):
        _, ref_box = segment_fabric(rgb)
        break

    def valid_box(box, shape):
        if box is None:
            return False
        w, h = shape[1], shape[0]
        bw, bh = box[2] - box[0], box[3] - box[1]
        return bw > 0.25 * w and bh > 0.25 * h and (bw * bh) < 0.98 * w * h

    for fi, rgb in enumerate(decode_prefix(prefix_path, extradata)):
        if fi >= n_frames:
            break
        if fi in static_at:
            k = static_at[fi]
            _, box = segment_fabric(rgb)
            if not valid_box(box, rgb.shape[:2]):
                box = ref_box
            if box is None:
                box = (0, 0, rgb.shape[1], rgb.shape[0])
            boxes[k] = box
            crop = rgb[box[1]:box[3], box[0]:box[2]]
            if crop.size == 0:
                crop = rgb
            crop = cv2.resize(crop, (data_cfg.static_size, data_cfg.static_size),
                              interpolation=cv2.INTER_AREA)
            static_raw[k] = crop
            static_gabor[k] = gabor_enhance(crop)
            static_done[k] = True
        if fi in dyn_row:
            # Reuse the bbox of the clip that contains this frame.
            owner = None
            for k, s in enumerate(starts):
                if s <= fi <= s + span - 1:
                    owner = k
                    break
            if owner is not None and owner in boxes:
                roi = wrinkle_roi(boxes[owner], rgb.shape[:2])
            elif ref_box is not None:
                roi = wrinkle_roi(ref_box, rgb.shape[:2])
            else:
                roi = (0, 0, rgb.shape[1], rgb.shape[0])
            dyn[dyn_row[fi]] = (roi_gray(rgb, roi, data_cfg.roi_size) * 255).astype(np.uint8)
            filled[dyn_row[fi]] = True

    if not static_done.all() or not filled.all():
        print(f"[warn] {video['video_id']}: decoded {filled.sum()}/{len(dyn_idx)} "
              f"dynamic, {static_done.sum()}/{len(starts)} static frames")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path,
             static=static_raw, static_gabor=static_gabor,
             dynamic=dyn, dyn_src=np.asarray(dyn_idx, np.int32),
             starts=starts.astype(np.int32),
             label=np.int32(video["class_id"]), wind=np.int32(video["wind"]),
             class_name=np.asarray(video["class_name"]))
    return {
        "video_id": video["video_id"],
        "num_frames": int(n_frames),
        "num_clips": int(len(starts)),
        "dyn_frames": int(len(dyn_idx)),
    }


def write_records(cache_dir: Path, videos: Sequence[Dict],
                  video_infos: Sequence[Dict], num_classes: int) -> List[ClipRecord]:
    info_by_id = {v["video_id"]: v for v in video_infos}
    records: List[ClipRecord] = []
    kept: List[Dict] = []
    for video in videos:
        info = info_by_id.get(video["video_id"])
        if info is None:
            continue
        path = cache_dir / "videos" / f"{video['video_id']}.npz"
        with np.load(path, allow_pickle=False) as data:
            starts = data["starts"]
        for k, start in enumerate(starts):
            records.append(ClipRecord(
                clip_id=len(records),
                video_id=video["video_id"],
                path=f"videos/{video['video_id']}.npz",
                class_id=int(video["class_id"]),
                class_name=video["class_name"],
                wind=int(video["wind"]),
                specimen=0,
                start=int(start),
                index_in_video=int(k),
            ))
        kept.append({**video, **info})
    meta = {
        "num_classes": num_classes,
        "class_names": sorted({v["class_name"] for v in videos}),
        "winds": sorted({v["wind"] for v in videos}),
        "videos": kept,
        "source": "MIT material-properties videos (prefix fragments)",
    }
    (cache_dir / "records.json").write_text(json.dumps(
        [asdict(r) for r in records], indent=1))
    (cache_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return records


# ---------------------------------------------------------------------------
# Dataset over the clip cache
# ---------------------------------------------------------------------------
def crop_fraction(roi: np.ndarray, block: str, rng, patch_size: int,
                  dynamic_input: str) -> np.ndarray:
    if dynamic_input == "whole_roi":
        patch = roi
    else:
        r, c = select_block(roi, block, rng)
        h, w = roi.shape
        y0, y1 = int(r * h / 3), int((r + 1) * h / 3)
        x0, x1 = int(c * w / 3), int((c + 1) * w / 3)
        patch = roi[y0:y1, x0:x1]
    return cv2.resize(patch, (patch_size, patch_size),
                      interpolation=cv2.INTER_AREA)


class RealClipDataset(Dataset):
    """Serves cached clips for the real-video experiment."""

    def __init__(self, records: Sequence[ClipRecord], cache_dir: str | Path,
                 data_cfg: DataConfig, variant: VariantConfig,
                 max_cached_videos: int = 12):
        self.records = list(records)
        self.cache_dir = Path(cache_dir)
        self.cfg = data_cfg
        self.variant = variant
        self.max_cached_videos = max_cached_videos
        self._videos: "OrderedDict[str, Dict[str, np.ndarray]]" = OrderedDict()
        self.static_offset = data_cfg.clip_frames // 2 - 1

    def __len__(self) -> int:
        return len(self.records)

    def _video(self, video_id: str) -> Dict[str, np.ndarray]:
        if video_id in self._videos:
            self._videos.move_to_end(video_id)
            return self._videos[video_id]
        with np.load(self.cache_dir / "videos" / f"{video_id}.npz",
                     allow_pickle=False) as data:
            item = {k: np.asarray(data[k]) for k in
                    ("static", "static_gabor", "dynamic", "dyn_src")}
        self._videos[video_id] = item
        if len(self._videos) > self.max_cached_videos:
            self._videos.pop(next(iter(self._videos)))
        return item

    def _dynamic_indices(self, rec: ClipRecord) -> List[int]:
        t, r = self.cfg.clip_frames, self.cfg.sample_interval
        base = [rec.start + i * r for i in range(t)]
        center = base[self.static_offset]
        if self.variant.order == "ordered":
            return base
        if self.variant.order == "repeated":
            return [center] * t
        if self.variant.order == "shuffled":
            rng = _stable_rng("shuffle", rec.video_id, rec.start, t)
            perm = rng.permutation(t)
            return [base[i] for i in perm]
        raise ValueError(f"Unknown order {self.variant.order!r}")

    def __getitem__(self, index: int):
        rec = self.records[index]
        video = self._video(rec.video_id)
        static = video["static_gabor" if self.cfg.gabor else "static"][rec.index_in_video]
        if static.shape[0] != self.cfg.static_size:
            static = cv2.resize(static, (self.cfg.static_size, self.cfg.static_size),
                                interpolation=cv2.INTER_AREA)
        static_t = torch.from_numpy(static.astype(np.float32) / 255.0).permute(2, 0, 1)
        static_t = (static_t - 0.5) / 0.5

        dyn_src = video["dyn_src"]
        patches = []
        for frame_idx in self._dynamic_indices(rec):
            row = int(np.searchsorted(dyn_src, frame_idx))
            roi = video["dynamic"][row].astype(np.float32) / 255.0
            rng = _stable_rng("block", rec.video_id, rec.start, frame_idx)
            patches.append(crop_fraction(roi, self.variant.block, rng,
                                         self.cfg.patch_size,
                                         self.variant.dynamic_input))
        dyn_t = torch.from_numpy(np.stack(patches, axis=0)[:, None, :, :]).float()
        if self.cfg.dynamic_norm == "clip":
            dyn_t = (dyn_t - dyn_t.mean()) / dyn_t.std().clamp_min(1e-5)
        else:
            dyn_t = (dyn_t - 0.5) / 0.5
        return {"static": static_t, "dynamic": dyn_t,
                "label": torch.tensor(rec.class_id, dtype=torch.long),
                "clip_index": torch.tensor(index, dtype=torch.long)}
