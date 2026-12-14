#!/usr/bin/env python3
"""Run RQ1 baselines (SVM / LSTM / CNN+LSTM / GCN3) on the same wind folds."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctsfg.baselines import (BaselineDataset, CNNLSTMBaseline, FeatureBank,
                             GCN3Baseline, LSTMBaseline, SVMBaseline, collate,
                             evaluate_baseline, train_neural_baseline,
                             train_svm_baseline)
from ctsfg.config import ExperimentConfig, FOLD_DEFINITIONS
from ctsfg.data.dataset import (VideoStore, build_clip_records, load_manifest,
                                select_records)
from ctsfg.metrics import confusion_matrix, macro_metrics
from ctsfg.utils import (configure_threads, count_parameters, mean_std,
                         save_json, set_seed)


def measure_latency(model, loader, device):
    times = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            dynamic = batch["dynamic"].to(device)
            static = batch["static"].to(device)
            t0 = time.perf_counter()
            model(dynamic, static)
            times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/small.yaml")
    parser.add_argument("--tag", default="baselines_small")
    parser.add_argument("--folds", default="F1,F2,F3")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--epochs", type=int, default=0)
    args = parser.parse_args()

    cfg = ExperimentConfig.load(args.config)
    configure_threads(cfg.train.num_threads)
    folds = [f.strip() for f in args.folds.split(",") if f.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    epochs = args.epochs or cfg.train.epochs
    device = torch.device("cuda" if torch.cuda.is_available() and
                          cfg.train.device.startswith("cuda") else "cpu")
    manifest = load_manifest(cfg.data.root, cfg.data.manifest)
    records = build_clip_records(manifest, cfg.data)
    store = VideoStore(cfg.data.root)
    print(f"building baseline feature bank for {len(records)} clips ...")
    bank = FeatureBank(records, cfg.data.root, cfg.data.clip_frames,
                       cfg.data.sample_interval, store=store)
    out_dir = Path(cfg.output_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    model_factories = {
        "LSTM": lambda: LSTMBaseline(cfg.model.num_classes),
        "CNN+LSTM": lambda: CNNLSTMBaseline(cfg.model.num_classes),
        "GCN3": lambda: GCN3Baseline(cfg.model.num_classes),
    }
    runs = []
    for seed in seeds:
        for fold in folds:
            w_train, w_val, _, w_test = FOLD_DEFINITIONS[fold]
            train_recs = select_records(records, [w_train])
            val_recs = select_records(records, [w_val])
            test_recs = select_records(records, [w_test])
            train_ds = BaselineDataset(train_recs, bank)
            val_ds = BaselineDataset(val_recs, bank)
            test_ds = BaselineDataset(test_recs, bank)
            train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate)
            val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate)
            test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, collate_fn=collate)
            union_ds = BaselineDataset(list(train_recs) + list(val_recs), bank)
            union_loader = DataLoader(union_ds, batch_size=16, shuffle=True, collate_fn=collate)
            print(f"\n[baselines {fold} seed={seed}] train={len(train_ds)} "
                  f"val={len(val_ds)} test={len(test_ds)}")

            # ---- SVM ----
            set_seed(seed)
            svm = train_svm_baseline(train_loader, val_loader, test_loader,
                                     cfg.model.num_classes, seed)
            svm_model = svm.model
            svm_model.fit(union_loader)
            pred, labels = svm_model.predict(test_loader)
            cm = confusion_matrix(labels, pred, cfg.model.num_classes)
            svm_metrics = macro_metrics(cm)
            t0 = time.perf_counter()
            svm_model.predict(DataLoader(test_ds, batch_size=1, shuffle=False,
                                         collate_fn=collate))
            svm_latency = (time.perf_counter() - t0) * 1000 / len(test_ds)
            runs.append({"model": "SVM", "fold": fold, "seed": seed,
                         "test": svm_metrics, "best_val_f1": svm.best_val_f1,
                         "params": 0, "latency_ms": svm_latency,
                         "train_seconds": svm.seconds})
            print(f"[baselines {fold}] SVM test f1={svm_metrics['f1']*100:.2f}")

            # ---- neural baselines ----
            for name, factory in model_factories.items():
                set_seed(seed)
                model = factory()
                result = train_neural_baseline(model, train_loader, val_loader, epochs,
                                               device, num_classes=cfg.model.num_classes,
                                               patience=cfg.train.early_stop_patience)
                final_epoch = max(result.best_epoch, cfg.train.warmup_epochs + 1)
                set_seed(seed + 1)
                model2 = factory()
                refit = train_neural_baseline(model2, union_loader, None, epochs,
                                              device, num_classes=cfg.model.num_classes,
                                              max_epochs=final_epoch, monitor=False)
                metrics = evaluate_baseline(model2, test_loader, device,
                                            cfg.model.num_classes)
                latency = measure_latency(model2, test_loader, device)
                runs.append({"model": name, "fold": fold, "seed": seed,
                             "test": {k: metrics[k] for k in
                                      ("acc", "precision", "recall", "f1")},
                             "best_val_f1": result.best_val_f1,
                             "params": count_parameters(model2),
                             "latency_ms": latency,
                             "train_seconds": result.seconds + refit.seconds})
                np.savez_compressed(out_dir / f"pred_{name.replace('+', '')}_{fold}_s{seed}.npz",
                                    logits=metrics["logits"], labels=metrics["labels"])
                print(f"[baselines {fold}] {name} test f1={metrics['f1']*100:.2f} "
                      f"params={count_parameters(model2)/1e6:.2f}M latency={latency:.2f}ms")

    summary = {}
    for name in ["SVM", "LSTM", "CNN+LSTM", "GCN3"]:
        subset = [r for r in runs if r["model"] == name]
        if not subset:
            continue
        summary[name] = {
            key: mean_std([r["test"][key] for r in subset])
            for key in ("acc", "precision", "recall", "f1")
        }
        summary[name]["params"] = subset[0]["params"]
        summary[name]["latency_ms"] = float(np.median([r["latency_ms"] for r in subset]))
    print("\n" + "=" * 76)
    print("BASELINE SUMMARY (clip-level, mean +/- SD over folds)")
    print("=" * 76)
    print(f"{'method':10s} {'M-Acc':>10s} {'M-Pr':>10s} {'M-Re':>10s} {'M-F1':>10s} {'params':>9s} {'ms':>7s}")
    for name, s in summary.items():
        print(f"{name:10s} {s['acc']['mean']*100:7.2f}±{s['acc']['std']*100:.2f} "
              f"{s['precision']['mean']*100:7.2f}±{s['precision']['std']*100:.2f} "
              f"{s['recall']['mean']*100:7.2f}±{s['recall']['std']*100:.2f} "
              f"{s['f1']['mean']*100:7.2f}±{s['f1']['std']*100:.2f} "
              f"{s['params']/1e6:8.2f}M {s['latency_ms']:6.2f}")
    print("=" * 76)
    save_json(out_dir / "summary.json", {"runs": runs, "summary": summary,
                                        "config": cfg.to_dict()})


if __name__ == "__main__":
    main()
