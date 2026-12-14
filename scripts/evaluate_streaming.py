#!/usr/bin/env python3
"""Camera-to-edge style streaming evaluation on CPU.

For every held-out clip we measure the per-window post-acquisition latency
(U-Net ROI + Gabor static preprocessing, dynamic patch construction and one
batch-1 forward pass), the achieved decision rate and the deadline-miss rate
against the paper's h=8 (266.7 ms) and h=2 (66.7 ms) deadlines.  Camera
acquisition itself is not simulated; the measured quantity corresponds to the
paper's L_post, and an acquisition-inclusive estimate is reported separately.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctsfg.config import ExperimentConfig, FOLD_DEFINITIONS
from ctsfg.data.dataset import ClipDataset, VideoStore, build_clip_records, select_records
from ctsfg.experiments.runner import prepare_context
from ctsfg.experiments.variants import get_variant
from ctsfg.metrics import confusion_matrix, macro_metrics
from ctsfg.train import load_model_checkpoint


def evaluate_fold(cfg, ctx, variant, fold: str, checkpoint: Path, workload: dict,
                  device: torch.device):
    w_train, w_val, refit, w_test = FOLD_DEFINITIONS[fold]
    data_cfg = cfg.data
    data_cfg.window_stride = workload["stride"]
    records = build_clip_records(ctx.manifest, data_cfg)
    records = select_records(records, [w_test])
    ds = ClipDataset(records, data_cfg.root, data_cfg, variant,
                     store=ctx.store, segmentation=ctx.segmentation, use_cache=False)
    model = load_model_checkpoint(str(checkpoint), cfg, variant, device)

    # Warm the per-video segmentation cache outside the timed loop: the
    # cache segments all frames of a video on first access, which would
    # otherwise be charged to the first window of every video.
    if ctx.segmentation is not None:
        for video_id in {r.video_id for r in records}:
            rec = next(r for r in records if r.video_id == video_id)
            video = ctx.store.get(rec.path)
            ctx.segmentation.get(video_id, video["frames"])

    # warm-up (first-call CUDA/oneDNN kernels, U-Net caches)
    for i in range(min(3, len(ds))):
        item = ds[i]
        with torch.no_grad():
            model(item["static"][None], item["dynamic"][None])

    latencies, preds, labels = [], [], []
    pre_ms, fwd_ms = [], []
    for i in range(len(ds)):
        t0 = time.perf_counter()
        item = ds[i]
        t1 = time.perf_counter()
        static = item["static"][None]
        dynamic = item["dynamic"][None]
        with torch.no_grad():
            out = model(static, dynamic)
        t2 = time.perf_counter()
        latencies.append((t2 - t0) * 1000.0)
        pre_ms.append((t1 - t0) * 1000.0)
        fwd_ms.append((t2 - t1) * 1000.0)
        preds.append(int(out["logits"].argmax(dim=1).item()))
        labels.append(int(item["label"].item()))

    lat = np.asarray(latencies)
    cm = confusion_matrix(np.asarray(labels), np.asarray(preds), cfg.model.num_classes)
    metrics = macro_metrics(cm)
    deadline = workload["deadline_ms"]
    return {
        "fold": fold,
        "clips": len(ds),
        "post_p50_ms": float(np.median(lat)),
        "post_p95_ms": float(np.percentile(lat, 95)),
        "preprocess_p50_ms": float(np.median(pre_ms)),
        "forward_p50_ms": float(np.median(fwd_ms)),
        "throughput_decisions_s": float(1000.0 / lat.mean()),
        "deadline_ms": deadline,
        "deadline_misses": float((lat > deadline).mean()),
        "window_acquisition_s": workload["window_span_frames"] / 30.0,
        "nominal_e2e_ms": float(workload["window_span_frames"] / 30.0 * 1000.0 + np.median(lat)),
        "online_acc": metrics["acc"],
        "online_f1": metrics["f1"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/small.yaml")
    parser.add_argument("--tag", default="main_v3")
    parser.add_argument("--folds", default="F1,F2,F3")
    parser.add_argument("--variant", default="full")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    cfg = ExperimentConfig.load(args.config)
    ctx = prepare_context(cfg)
    variant = get_variant(args.variant)
    device = torch.device("cpu")
    ckpt_dir = Path(cfg.output_dir) / args.tag / "checkpoints"
    workloads = [
        {"name": "h8_nominal", "stride": cfg.data.window_stride,
         "deadline_ms": 1000.0 * 8 / 30.0, "window_span_frames": 32},
        {"name": "h2_high_overlap", "stride": 2,
         "deadline_ms": 1000.0 * 2 / 30.0, "window_span_frames": 32},
    ]
    out = {"tag": args.tag, "variant": args.variant, "device": "cpu",
           "note": ("L_post proxy on 4 CPU cores; camera acquisition not "
                    "simulated. Window span is 16 sampled frames at r=2 "
                    "(32 source frames), not the paper's 8-frame h."),
           "workloads": {}}
    for workload in workloads:
        results = []
        for fold in [f.strip() for f in args.folds.split(",") if f.strip()]:
            ckpt = ckpt_dir / f"{args.tag}_{variant.name}_{fold}_s0.pt"
            if not ckpt.exists():
                raise FileNotFoundError(ckpt)
            res = evaluate_fold(cfg, ctx, variant, fold, ckpt, workload, device)
            print(f"[stream {workload['name']} {fold}] p50={res['post_p50_ms']:.1f}ms "
                  f"p95={res['post_p95_ms']:.1f}ms tput={res['throughput_decisions_s']:.2f}/s "
                  f"miss={res['deadline_misses']*100:.1f}% acc={res['online_acc']*100:.2f}")
            results.append(res)
        summary = {}
        for key in ("post_p50_ms", "post_p95_ms", "preprocess_p50_ms", "forward_p50_ms",
                    "throughput_decisions_s", "deadline_misses", "nominal_e2e_ms",
                    "online_acc", "online_f1"):
            vals = [r[key] for r in results]
            summary[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        out["workloads"][workload["name"]] = {
            "deadline_ms": workload["deadline_ms"],
            "window_span_frames": workload["window_span_frames"],
            "per_fold": results,
            "summary": summary,
        }
    out_path = Path(args.out) if args.out else Path(cfg.output_dir) / args.tag / "streaming.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save = json.loads(json.dumps(out, default=float))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(save, f, indent=2)
    print(f"[stream] wrote {out_path}")


if __name__ == "__main__":
    main()
