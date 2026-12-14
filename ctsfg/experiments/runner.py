"""Shared experiment runner: builds source-video-disjoint wind folds, trains,
refits, evaluates, fits representation probes and aggregates results."""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..config import ExperimentConfig, FOLD_DEFINITIONS, VariantConfig
from ..data.dataset import (ClipDataset, ClipRecord, SegmentationCache, VideoStore,
                            build_clip_records, load_manifest, select_records)
from ..data.real import RealClipDataset
from ..models.ctsfg import CTSFG
from ..segmentation import FabricSegmenter
from ..train import (Trainer, evaluate_loader, extract_representations,
                     make_eval_loader, probe_representations)
from ..utils import (configure_threads, count_parameters, environment_summary,
                     mean_std, save_json, set_seed)


@dataclass
class Context:
    cfg: ExperimentConfig
    manifest: Dict
    records: list
    store: VideoStore
    segmentation: Optional[SegmentationCache]
    device: torch.device


def prepare_context(cfg: ExperimentConfig) -> Context:
    configure_threads(cfg.train.num_threads)
    set_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and
                          cfg.train.device.startswith("cuda") else "cpu")
    segmentation = None
    if cfg.data.cache_dir:
        cache = Path(cfg.data.cache_dir)
        records = [ClipRecord(**raw) for raw in
                   json.loads((cache / "records.json").read_text())]
        meta = json.loads((cache / "meta.json").read_text())
        manifest = {"meta": meta, "videos": meta.get("videos", [])}
        store = None
        print(f"[data] real cache {cache}: videos={len(meta['videos'])} "
              f"classes={meta['num_classes']} clips={len(records)} "
              f"winds={sorted({r.wind for r in records})}")
    else:
        manifest = load_manifest(cfg.data.root, cfg.data.manifest)
        records = build_clip_records(manifest, cfg.data)
        store = VideoStore(cfg.data.root)
        seg_ckpt = Path(cfg.data.seg_checkpoint) if cfg.data.seg_checkpoint else None
        if cfg.data.seg_mode == "unet":
            if seg_ckpt is not None and seg_ckpt.exists():
                segmenter = FabricSegmenter(seg_ckpt, device)
                segmentation = SegmentationCache(segmenter)
                print(f"[data] using U-Net segmenter {seg_ckpt}")
            else:
                print(f"[data] WARNING: U-Net checkpoint {seg_ckpt} not found; "
                      f"falling back to ground-truth fabric masks")
        else:
            print("[data] using ground-truth fabric masks")
        print(f"[data] videos={len(manifest['videos'])} classes={manifest['meta']['num_classes']} "
              f"clips={len(records)} winds={sorted({r.wind for r in records})}")
    return Context(cfg, manifest, records, store, segmentation, device)


def _make_dataset(ctx: Context, records: Sequence, variant: VariantConfig):
    if ctx.cfg.data.cache_dir:
        return RealClipDataset(records, ctx.cfg.data.cache_dir, ctx.cfg.data, variant)
    return ClipDataset(records, ctx.cfg.data.root, ctx.cfg.data, variant,
                       store=ctx.store, segmentation=ctx.segmentation)


def _build_model(cfg: ExperimentConfig, variant: VariantConfig) -> CTSFG:
    model_cfg = copy.deepcopy(cfg.model)
    model_cfg.fusion = variant.fusion
    model_cfg.branches = variant.branches
    model_cfg.dynamic_input = variant.dynamic_input
    return CTSFG(model_cfg, clip_frames=cfg.data.clip_frames,
                 patch_size=cfg.data.patch_size)


def _clean_metrics(metrics: Dict) -> Dict:
    out = {}
    for key, value in metrics.items():
        if key in ("logits", "labels"):
            continue
        if isinstance(value, np.ndarray):
            out[key] = value.tolist()
        elif isinstance(value, (np.floating, np.integer)):
            out[key] = value.item()
        else:
            out[key] = value
    return out


def _save_predictions(path: Path, metrics: Dict, records: Sequence) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        logits=metrics["logits"],
        labels=metrics["labels"],
        clip_ids=np.asarray([r.clip_id for r in records]),
        video_ids=np.asarray([r.video_id for r in records]),
        starts=np.asarray([r.start for r in records]),
        class_ids=np.asarray([r.class_id for r in records]),
        winds=np.asarray([r.wind for r in records]),
        specimens=np.asarray([r.specimen for r in records]),
    )


def _metric_keys() -> List[str]:
    return ["acc", "precision", "recall", "f1"]


def aggregate(runs: Sequence[Dict]) -> Dict:
    """First average folds within each seed, then mean/SD across seeds."""
    by_variant: Dict[str, List[Dict]] = {}
    for run in runs:
        by_variant.setdefault(run["variant"], []).append(run)
    summary: Dict[str, Dict] = {}
    for variant, variant_runs in by_variant.items():
        folds = sorted({r["fold"] for r in variant_runs})
        seeds = sorted({r["seed"] for r in variant_runs})
        per_fold = {}
        for fold in folds:
            fold_runs = [r for r in variant_runs if r["fold"] == fold]
            per_fold[fold] = {
                key: mean_std([r["test"][key] for r in fold_runs])
                for key in _metric_keys()
            }
        seed_means: Dict[int, Dict[str, List[float]]] = {s: {} for s in seeds}
        for seed in seeds:
            seed_runs = [r for r in variant_runs if r["seed"] == seed]
            for key in _metric_keys():
                seed_means[seed][key] = [r["test"][key] for r in seed_runs]
        overall = {}
        for key in _metric_keys():
            seed_avg = [float(np.mean(seed_means[s][key])) for s in seeds]
            overall[key] = mean_std(seed_avg)
        probe_summary: Dict[str, Dict] = {}
        probe_keys = set()
        for run in variant_runs:
            for rep, vals in run.get("probes", {}).items():
                for k in vals:
                    probe_keys.add((rep, k))
        for rep, k in sorted(probe_keys):
            vals = [run["probes"][rep][k] for run in variant_runs
                    if rep in run.get("probes", {}) and k in run["probes"][rep]]
            probe_summary.setdefault(rep, {})[k] = mean_std(vals)
        summary[variant] = {
            "overall": overall,
            "per_fold": per_fold,
            "per_seed": {str(s): {k: mean_std(v) for k, v in seed_means[s].items()}
                         for s in seeds},
            "probes": probe_summary,
            "num_runs": len(variant_runs),
        }
    return summary


def print_summary(summary: Dict) -> None:
    print("\n" + "=" * 88)
    print("VARIANT SUMMARY (clip-level, folds averaged per seed, mean +/- sample SD over seeds)")
    print("=" * 88)
    print(f"{'variant':10s} {'M-Acc':>10s} {'M-Pr':>10s} {'M-Re':>10s} {'M-F1':>10s}")
    for variant, data in summary.items():
        o = data["overall"]
        line = f"{variant:10s}"
        for key in ("acc", "precision", "recall", "f1"):
            line += f"  {o[key]['mean']*100:7.2f}±{o[key]['std']*100:.2f}"
        print(line)
    for variant, data in summary.items():
        if not data["probes"]:
            continue
        print(f"\nrepresentation probes [{variant}] (macro-AUC):")
        for rep in ("static", "dynamic", "fused"):
            if rep in data["probes"] and "auc" in data["probes"][rep]:
                p = data["probes"][rep]["auc"]
                a = data["probes"][rep]["acc"]
                print(f"  {rep:8s} AUC={p['mean']:.4f}±{p['std']:.4f}  "
                      f"acc={a['mean']*100:.2f}%")
    print("=" * 88 + "\n")


def run_variant(ctx: Context, variant: VariantConfig, tag: str,
                folds: Sequence[str], seeds: Sequence[int],
                out_dir: Path, checkpoint_dir: Optional[Path] = None) -> List[Dict]:
    cfg = ctx.cfg
    runs: List[Dict] = []
    for seed in seeds:
        for fold in folds:
            if fold not in FOLD_DEFINITIONS:
                raise KeyError(f"Unknown fold {fold!r}")
            w_train, w_val, refit_winds, w_test = FOLD_DEFINITIONS[fold]
            set_seed(int(seed))
            train_recs = select_records(ctx.records, [w_train])
            val_recs = select_records(ctx.records, [w_val])
            test_recs = select_records(ctx.records, [w_test])
            if not train_recs or not val_recs or not test_recs:
                raise RuntimeError(f"Empty split in fold {fold}: "
                                   f"{len(train_recs)}/{len(val_recs)}/{len(test_recs)}")
            train_ds = _make_dataset(ctx, train_recs, variant)
            val_ds = _make_dataset(ctx, val_recs, variant)
            test_ds = _make_dataset(ctx, test_recs, variant)
            model = _build_model(cfg, variant)
            prefix = f"[{tag}/{variant.name}/{fold}/s{seed}]"
            print(f"\n{prefix} clips train={len(train_recs)} val={len(val_recs)} "
                  f"test={len(test_recs)} | params={count_parameters(model)/1e6:.2f}M")
            trainer = Trainer(model, train_ds, cfg, variant, ctx.device,
                              val_ds=val_ds, log_prefix=prefix)
            result = trainer.fit()
            val_metrics = evaluate_loader(trainer.model, trainer.val_loader, ctx.device,
                                          cfg.model.num_classes)
            print(f"{prefix} inner-val acc={val_metrics['acc']*100:.2f} "
                  f"f1={val_metrics['f1']*100:.2f}")

            final_trainer = trainer
            final_result = result
            final_model = trainer.model
            if cfg.train.refit:
                union_ds = _make_dataset(ctx, list(train_recs) + list(val_recs), variant)
                model2 = _build_model(cfg, variant)
                total_epochs = max(result.best_epoch, cfg.train.warmup_epochs + 1)
                trainer2 = Trainer(model2, union_ds, cfg, variant, ctx.device,
                                   val_ds=None, log_prefix=prefix + "[refit]")
                result2 = trainer2.fit(max_epochs=total_epochs, monitor=False)
                final_trainer, final_result, final_model = trainer2, result2, trainer2.model
                train_for_probe = union_ds
            else:
                train_for_probe = train_ds

            test_loader = make_eval_loader(test_ds, cfg)
            metrics = evaluate_loader(final_model, test_loader, ctx.device,
                                      cfg.model.num_classes)
            print(f"{prefix} TEST acc={metrics['acc']*100:.2f} "
                  f"precision={metrics['precision']*100:.2f} "
                  f"recall={metrics['recall']*100:.2f} f1={metrics['f1']*100:.2f} "
                  f"alpha_s={metrics['alpha_static']:.2f}")

            probes = {}
            if cfg.probes:
                probe_train_loader = make_eval_loader(train_for_probe, cfg)
                train_reps = extract_representations(final_model, probe_train_loader,
                                                     ctx.device)
                test_reps = extract_representations(final_model, test_loader, ctx.device)
                probes = probe_representations(train_reps, test_reps,
                                               cfg.model.num_classes)
                for rep, vals in probes.items():
                    print(f"{prefix} probe {rep}: acc={vals['acc']*100:.2f} "
                          f"auc={vals['auc']:.4f}")

            run = {
                "variant": variant.name,
                "tag": tag,
                "fold": fold,
                "seed": int(seed),
                "winds": {"train": w_train, "val": w_val,
                          "refit": refit_winds, "test": w_test},
                "clips": {"train": len(train_recs), "val": len(val_recs),
                          "test": len(test_recs)},
                "params": count_parameters(final_model),
                "best_epoch": final_result.best_epoch,
                "pca_components": final_result.pca_components,
                "inner_val": {k: val_metrics[k] for k in _metric_keys()},
                "test": _clean_metrics(metrics),
                "probes": probes,
                "train_seconds": final_result.train_seconds,
                "history": final_result.history,
            }
            runs.append(run)

            pred_dir = out_dir / "predictions"
            _save_predictions(pred_dir / f"{tag}_{variant.name}_{fold}_s{seed}.npz",
                              metrics, test_recs)
            if cfg.train.save_checkpoint:
                checkpoint_dir = checkpoint_dir or (out_dir / "checkpoints")
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                final_trainer.save(
                    str(checkpoint_dir / f"{tag}_{variant.name}_{fold}_s{seed}.pt"),
                    final_result,
                    extra={"variant": variant.name, "fold": fold, "seed": seed,
                           "test": {k: metrics[k] for k in _metric_keys()}})
    return runs


def run_experiment(cfg: ExperimentConfig, variants: Sequence[VariantConfig],
                   tag: str, folds: Optional[Sequence[str]] = None,
                   seeds: Optional[Sequence[int]] = None) -> Dict:
    ctx = prepare_context(cfg)
    out_dir = Path(cfg.output_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    all_runs: List[Dict] = []
    started = time.time()
    for variant in variants:
        all_runs.extend(run_variant(ctx, variant, tag,
                                    folds or cfg.folds, seeds or cfg.seeds, out_dir))
    summary = aggregate(all_runs)
    print_summary(summary)
    save_json(out_dir / "runs.json", {"runs": all_runs})
    save_json(out_dir / "summary.json", {
        "tag": tag,
        "variants": [v.name for v in variants],
        "folds": list(folds or cfg.folds),
        "seeds": list(seeds or cfg.seeds),
        "environment": environment_summary(),
        "config": cfg.to_dict(),
        "aggregate": summary,
        "elapsed_seconds": time.time() - started,
    })
    print(f"[done] {len(all_runs)} runs in {time.time() - started:.1f}s -> {out_dir}")
    return {"runs": all_runs, "summary": summary}
