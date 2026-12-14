"""Synthetic fabric-wind video generator used as a stand-in for the MIT
Fabric Properties Dataset (Bouman et al., ICCV 2013), whose public videos are
not redistributed with this reproduction.

Design goal: each fabric class is defined by a *static appearance* (colour and
weave/print pattern) and a *mechanical stiffness*.  Two classes deliberately
share one appearance and differ only in stiffness, so a static-only model
cannot separate them.  Conversely, dynamic wrinkle shading is rendered in
grayscale.  The dataset therefore reproduces the paper's premise that static
appearance and wind-induced deformation carry complementary information.

Outputs
-------
data/synthetic/
    videos/v0000.npz ...        frames uint8[N,H,W,3], fabric_mask, roi_mask
    manifest.json               per-video metadata
    classes.json                class table
    preview.png                 optional contact sheet
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


# A common weave is shared by every class so that the grayscale dynamic
# branch cannot recover the colour identity.  Base colours are chosen with
# similar luminance (~0.33-0.41) for the same reason.
APPEARANCES: List[Dict] = [
    {"name": "crimson", "rgb": (0.60, 0.22, 0.25), "pattern": "weave"},
    {"name": "cobalt", "rgb": (0.22, 0.33, 0.62), "pattern": "weave"},
    {"name": "emerald", "rgb": (0.20, 0.52, 0.36), "pattern": "weave"},
    {"name": "amber", "rgb": (0.55, 0.42, 0.14), "pattern": "weave"},
    {"name": "violet", "rgb": (0.44, 0.28, 0.56), "pattern": "weave"},
    {"name": "teal", "rgb": (0.18, 0.50, 0.47), "pattern": "weave"},
]
STIFFNESS_LEVELS = [0.24, 0.82]  # soft, stiff


@dataclass
class WindCondition:
    level: int
    speed: float
    frequency: float
    sway: float


WINDS = [
    WindCondition(1, 0.72, 0.92, 0.075),
    WindCondition(2, 1.00, 1.00, 0.115),
    WindCondition(3, 1.30, 1.08, 0.160),
]

FRAME_H = 128
FRAME_W = 128
BOX_X0, BOX_X1 = 14, 114
BOX_Y0, BOX_Y1 = 12, 120
FPS = 30.0


def _make_texture(pattern: str, base_rgb: np.ndarray, rng: np.random.Generator,
                  size: int = 384) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    tex = np.ones((size, size, 3), dtype=np.float32) * base_rgb[None, None, :]

    # fine weave texture (kept low-frequency so in-plane sway does not alias
    # into the temporal band used by the stiffness cue)
    weave = 0.020 * np.sin(2 * np.pi * xx / 8.0) * np.sin(2 * np.pi * yy / 8.0)
    tex = tex + weave[..., None]

    if pattern == "weave":
        cross = 0.022 * np.sin(2 * np.pi * xx / 9.0) * np.sin(2 * np.pi * yy / 9.0)
        slub = 0.016 * np.sin(2 * np.pi * xx / 19.0 + 0.7 * np.sin(2 * np.pi * yy / 27.0))
        tex *= (1.0 + cross + slub)[..., None]
    elif pattern == "stripe":
        period = 26
        band = ((xx // (period // 2)).astype(np.int32) % 2).astype(np.float32)
        tex *= (0.78 + 0.30 * band)[..., None]
        fine = 0.05 * (0.5 + 0.5 * np.sin(2 * np.pi * xx / 2.0))
        tex += fine[..., None]
    elif pattern == "checker":
        period = 30
        cell = ((xx // period).astype(np.int32) + (yy // period).astype(np.int32)) % 2
        tex *= (0.74 + 0.36 * cell.astype(np.float32))[..., None]
        edge = np.minimum(xx % period, period - xx % period)
        edge2 = np.minimum(yy % period, period - yy % period)
        lines = ((edge < 2.0) | (edge2 < 2.0)).astype(np.float32)
        tex *= (1.0 - 0.18 * lines)[..., None]
    elif pattern == "twill":
        phase = ((xx + 1.8 * yy) % 12.0) / 12.0
        ridge = 0.5 + 0.5 * np.sin(2 * np.pi * phase)
        tex *= (0.80 + 0.34 * ridge)[..., None]
        fine = 0.05 * np.sin(2 * np.pi * (xx - 1.8 * yy) / 3.0)
        tex += fine[..., None]
    elif pattern == "plain":
        tex *= (0.94 + 0.10 * (0.5 + 0.5 * np.sin(2 * np.pi * yy / 6.0)))[..., None]
        for _ in range(220):
            cx, cy = rng.integers(4, size - 4, size=2)
            tex[cy:cy + 2, cx:cx + 2] *= 0.90
    elif pattern == "dots":
        dot = np.zeros((size, size), dtype=np.float32)
        period = 40
        for cy in range(period // 2, size, period):
            for cx in range(period // 2, size, period):
                cv2.circle(dot, (int(cx), int(cy)), 8, 1.0, -1)
        dot = cv2.GaussianBlur(dot, (5, 5), 1.0)
        tex *= (0.76 + 0.30 * dot)[..., None]
    elif pattern == "herringbone":
        zig = np.abs(((xx // 10) % 2) * 2 - 1).astype(np.float32)
        phase = ((yy + 8.0 * zig) % 14.0) / 14.0
        ridge = 0.5 + 0.5 * np.sin(2 * np.pi * phase)
        tex *= (0.78 + 0.36 * ridge)[..., None]
    else:
        raise ValueError(pattern)

    # gentle fibre noise and vignette-free variation
    tex += rng.normal(0.0, 0.012, size=tex.shape).astype(np.float32)
    return np.clip(tex, 0.02, 1.0)


def _background(rng: np.random.Generator, illum: float) -> np.ndarray:
    yy, xx = np.mgrid[0:FRAME_H, 0:FRAME_W].astype(np.float32)
    base = 0.30 + 0.10 * (yy / FRAME_H) + 0.03 * (xx / FRAME_W)
    wall = np.stack([base * 0.95, base * 1.0, base * 1.05], axis=-1)
    wall += rng.normal(0.0, 0.008, size=wall.shape).astype(np.float32)
    wall = np.clip(wall * illum, 0.0, 1.0)

    # horizontal mounting bar
    cv2.rectangle(wall, (6, 4), (FRAME_W - 6, 11), (0.18, 0.19, 0.21), -1)
    cv2.line(wall, (6, 6), (FRAME_W - 6, 6), (0.45, 0.46, 0.48), 1)
    return wall.astype(np.float32)


def _render_video(class_meta: Dict, specimen: int, wind: WindCondition,
                  frames: int, rng: np.random.Generator,
                  illum: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    appearance = APPEARANCES[class_meta["appearance_id"]]
    base_rgb = np.array(appearance["rgb"], dtype=np.float32)
    color_jitter = np.array([1.0, 0.94, 1.06], dtype=np.float32) ** rng.uniform(-0.6, 0.6)
    base_rgb = np.clip(base_rgb * color_jitter, 0.03, 1.0)
    tex = _make_texture(appearance["pattern"], base_rgb, rng)

    texture_rot = rng.uniform(-8.0, 8.0)
    rot = cv2.getRotationMatrix2D((tex.shape[1] / 2, tex.shape[0] / 2), texture_rot, 1.0)
    tex = cv2.warpAffine(tex, rot, (tex.shape[1], tex.shape[0]), borderMode=cv2.BORDER_REFLECT)

    stiff = float(class_meta["stiffness"]) + rng.uniform(-0.05, 0.05)
    stiff = float(np.clip(stiff, 0.05, 0.95))
    phase0 = rng.uniform(0, 2 * np.pi)
    phase1 = rng.uniform(0, 2 * np.pi)
    phase2 = rng.uniform(0, 2 * np.pi)
    # Stiffness controls *temporal* behaviour (oscillation frequency and
    # propagation) while the spatial fold wavelength and amplitude are
    # class-independent.  A single frame therefore carries little stiffness
    # information; the 16-frame sequence does.
    freq = wind.frequency * rng.uniform(0.97, 1.03)
    freq_t = (0.30 + 3.20 * stiff) * freq
    sway_gain = wind.sway * rng.uniform(0.9, 1.1)

    hy, wx = np.mgrid[0:BOX_Y1 - BOX_Y0, 0:BOX_X1 - BOX_X0].astype(np.float32)
    v = hy / (BOX_Y1 - BOX_Y0 - 1.0)   # 0 at top, 1 at bottom
    u = wx / (BOX_X1 - BOX_X0 - 1.0)
    env = np.power(v, 1.35)

    # Spatial folds are shared across classes; stiffness only changes how
    # fast the fold pattern travels and how quickly it oscillates.
    k = 3.4 * (0.92 + 0.16 * wind.speed)
    k_diag = 1.5

    bg = _background(rng, illum)
    mask = np.zeros((FRAME_H, FRAME_W), dtype=np.uint8)
    mask[BOX_Y0:BOX_Y1, BOX_X0:BOX_X1] = 1
    roi = np.zeros((FRAME_H, FRAME_W), dtype=np.uint8)
    roi[int(BOX_Y0 + 0.30 * (BOX_Y1 - BOX_Y0)):int(BOX_Y0 + 0.92 * (BOX_Y1 - BOX_Y0)),
        int(BOX_X0 + 0.06 * (BOX_X1 - BOX_X0)):int(BOX_X0 + 0.94 * (BOX_X1 - BOX_X0))] = 1
    roi &= mask

    out = np.zeros((frames, FRAME_H, FRAME_W, 3), dtype=np.uint8)
    tex_h, tex_w = tex.shape[:2]

    for t in range(frames):
        time = t / FPS
        phase = k * (4.0 * v + 0.28 * np.sin(2 * np.pi * u + phase2)) \
            - 2 * np.pi * freq_t * time + phase0
        phase_d = k_diag * (u + 1.1 * v) - 2 * np.pi * (freq_t * 0.75) * time + phase1

        # Rendering: a travelling sinusoidal fold pattern whose temporal
        # frequency equals freq_t.  Keeping the shading linear avoids the
        # harmonics that a clipped Lambertian model would inject, so the
        # temporal frequency is a clean, wind-robust stiffness cue while the
        # spatial pattern (wavelength/contrast) stays class-independent.
        shade = 0.72 + 0.40 * np.sin(phase) * env + 0.18 * np.sin(phase_d) * env

        # In-plane motion: slow global sway plus a mild fold displacement.
        # Its frequency is not tied to stiffness so it acts as a nuisance
        # factor that the encoder must ignore.
        sway = sway_gain * np.sin(2 * np.pi * 0.55 * time + phase2 + 0.4) * env
        dx = 0.05 * sway + 0.008 * np.sin(phase + 0.7) * env
        dy = 0.008 * np.sin(phase_d + 1.2) * env + 0.010 * env
        map_x = np.clip((u + dx) * (tex_w - 1), 0, tex_w - 1).astype(np.float32)
        map_y = np.clip((v + dy) * (tex_h - 1), 0, tex_h - 1).astype(np.float32)
        warped = cv2.remap(tex, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)

        fabric = np.clip(warped * shade[..., None], 0.0, 1.0)
        # subtle contact shadow at the left/right edges
        edge = np.minimum(u, 1.0 - u)
        fabric *= (0.86 + 0.14 * np.clip(edge / 0.05, 0.0, 1.0))[..., None]

        frame = bg.copy()
        frame[BOX_Y0:BOX_Y1, BOX_X0:BOX_X1] = fabric
        # mounting clips
        cv2.rectangle(frame, (BOX_X0 + 3, BOX_Y0 - 3), (BOX_X0 + 9, BOX_Y0 + 2), (0.2, 0.2, 0.2), -1)
        cv2.rectangle(frame, (BOX_X1 - 10, BOX_Y0 - 3), (BOX_X1 - 4, BOX_Y0 + 2), (0.2, 0.2, 0.2), -1)
        flicker = 1.0 + 0.006 * np.sin(2 * np.pi * 0.7 * time + phase1)
        frame = np.clip(frame * flicker * 255.0, 0, 255).astype(np.uint8)
        out[t] = frame

    return out, mask, roi


def build_classes() -> List[Dict]:
    classes = []
    for app_id, app in enumerate(APPEARANCES):
        for level, stiff in enumerate(STIFFNESS_LEVELS):
            tag = "soft" if level == 0 else "stiff"
            classes.append({
                "class_id": len(classes),
                "name": f"{app['name']}_{tag}",
                "appearance_id": app_id,
                "appearance": app["name"],
                "stiffness_level": level,
                "stiffness": stiff,
            })
    return classes


def generate_dataset(root: str | Path, frames: int = 48, specimens: int = 2,
                     winds: Tuple[int, ...] = (1, 2, 3), seed: int = 0,
                     preview: bool = True) -> Dict:
    root = Path(root)
    (root / "videos").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    classes = build_classes()
    manifest = {"meta": {"frames": frames, "fps": FPS, "frame_size": [FRAME_H, FRAME_W],
                         "num_classes": len(classes), "source": "synthetic"},
                "videos": []}

    video_id = 0
    preview_frames = []
    for cls in classes:
        for specimen in range(specimens):
            for wind in WINDS:
                if wind.level not in winds:
                    continue
                illum = float(rng.uniform(0.94, 1.06))
                vid_seed = int(rng.integers(0, 2**31 - 1))
                local_rng = np.random.default_rng(vid_seed)
                vid, mask, roi = _render_video(cls, specimen, wind, frames, local_rng, illum)
                name = f"v{video_id:04d}"
                np.savez_compressed(root / "videos" / f"{name}.npz",
                                    frames=vid, fabric_mask=mask, roi_mask=roi)
                manifest["videos"].append({
                    "video_id": name,
                    "path": f"videos/{name}.npz",
                    "class_id": cls["class_id"],
                    "class_name": cls["name"],
                    "appearance_id": cls["appearance_id"],
                    "appearance": cls["appearance"],
                    "stiffness_level": cls["stiffness_level"],
                    "stiffness": cls["stiffness"],
                    "specimen": specimen,
                    "wind": wind.level,
                    "illumination": illum,
                    "num_frames": frames,
                    "seed": vid_seed,
                })
                if len(preview_frames) < 12 and video_id % 6 == 0:
                    preview_frames.append(cv2.cvtColor(vid[frames // 2], cv2.COLOR_RGB2BGR))
                video_id += 1

    with open(root / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(root / "classes.json", "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)

    if preview and preview_frames:
        tiles = []
        for idx, img in enumerate(preview_frames):
            label = manifest["videos"][min(idx * 6, len(manifest["videos"]) - 1)]["class_name"]
            img = cv2.resize(img, (160, 160), interpolation=cv2.INTER_NEAREST)
            cv2.putText(img, label[:18], (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(img)
        rows = [np.concatenate(tiles[i:i + 4], axis=1) for i in range(0, len(tiles), 4)]
        sheet = np.concatenate(rows, axis=0)
        cv2.imwrite(str(root / "preview.png"), sheet)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic fabric-wind videos")
    parser.add_argument("--root", default="data/synthetic")
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--specimens", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()
    manifest = generate_dataset(args.root, frames=args.frames, specimens=args.specimens,
                                seed=args.seed, preview=not args.no_preview)
    print(f"Wrote {len(manifest['videos'])} videos to {args.root}")
    print(f"Classes: {manifest['meta']['num_classes']}, frames/video: {args.frames}")


if __name__ == "__main__":
    main()
