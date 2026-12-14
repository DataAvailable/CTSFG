#!/usr/bin/env python3
"""Build the real-video clip cache from downloaded MP4 prefixes.

Example:
    python3 scripts/build_real_cache.py --clips-per-video 16
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ctsfg.config import DataConfig  # noqa: E402
from ctsfg.data.real import build_video_cache, write_records  # noqa: E402

PATTERN = re.compile(r"cloth(\d+)_wind(\d+)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="data/mit/prefix")
    parser.add_argument("--extradata", default="data/mit/extradata.bin")
    parser.add_argument("--out", default="data/mit/cache")
    parser.add_argument("--clips-per-video", type=int, default=16)
    parser.add_argument("--static-size", type=int, default=224)
    parser.add_argument("--roi-size", type=int, default=96)
    parser.add_argument("--max-videos", type=int, default=0)
    args = parser.parse_args()

    prefix_dir = Path(args.prefix)
    out_dir = Path(args.out)
    extradata = Path(args.extradata).read_bytes()
    data_cfg = DataConfig(static_size=args.static_size, roi_size=args.roi_size,
                          max_clips_per_video=args.clips_per_video,
                          num_classes=30)

    videos = []
    for path in sorted(prefix_dir.glob("*.h264part")):
        match = PATTERN.search(path.stem)
        if not match:
            continue
        cloth, wind = int(match.group(1)), int(match.group(2))
        videos.append({
            "video_id": path.stem,
            "class_id": cloth - 1,
            "class_name": f"cloth{cloth:04d}",
            "wind": wind,
            "prefix": str(path),
        })
    if args.max_videos:
        videos = videos[: args.max_videos]
    print(f"{len(videos)} prefix videos -> {out_dir}")

    infos = []
    started = time.time()
    for i, video in enumerate(videos, 1):
        out_path = out_dir / "videos" / f"{video['video_id']}.npz"
        if out_path.exists():
            meta_path = out_dir / f"videos/{video['video_id']}.json"
            if meta_path.exists():
                infos.append(json.loads(meta_path.read_text()))
                print(f"[{i}/{len(videos)}] [skip] {video['video_id']}")
                continue
        t0 = time.time()
        info = build_video_cache(Path(video["prefix"]), extradata, video,
                                 data_cfg, out_path)
        if info is None:
            continue
        (out_dir / f"videos/{video['video_id']}.json").write_text(json.dumps(info, indent=1))
        infos.append(info)
        print(f"[{i}/{len(videos)}] {video['video_id']}: {info['num_frames']} frames, "
              f"{info['num_clips']} clips in {time.time() - t0:.1f}s")

    records = write_records(out_dir, videos, infos, data_cfg.num_classes)
    print(f"[done] {len(records)} clips from {len(infos)} videos "
          f"in {time.time() - started:.0f}s")
    winds = {}
    for r in records:
        winds.setdefault(r.wind, 0)
        winds[r.wind] += 1
    print("clips per wind:", dict(sorted(winds.items())))


if __name__ == "__main__":
    main()
