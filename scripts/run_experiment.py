#!/usr/bin/env python3
"""Run cross-wind CTSFG experiments / ablations."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctsfg.config import ExperimentConfig, apply_overrides
from ctsfg.experiments.runner import run_experiment
from ctsfg.experiments.variants import get_variant, get_variant_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/small.yaml")
    parser.add_argument("--variants", default="main",
                        help="variant set (main|table7|table8|table10|all) or comma list")
    parser.add_argument("--tag", default="")
    parser.add_argument("--folds", default="", help="comma list, e.g. F1,F2")
    parser.add_argument("--seeds", default="", help="comma list, e.g. 0,1")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--no-refit", action="store_true")
    parser.add_argument("--no-probes", action="store_true")
    parser.add_argument("--no-checkpoints", action="store_true")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args()

    cfg = ExperimentConfig.load(args.config)
    if args.epochs:
        cfg.train.epochs = args.epochs
    if args.no_refit:
        cfg.train.refit = False
    if args.no_probes:
        cfg.probes = False
    if args.no_checkpoints:
        cfg.train.save_checkpoint = False
    if args.overrides:
        cfg = apply_overrides(cfg, args.overrides)
    folds = [f.strip() for f in args.folds.split(",") if f.strip()] or None
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] or None
    variants = [get_variant(name) for name in get_variant_list(args.variants)]
    tag = args.tag or ("_".join(v.name for v in variants) if len(variants) <= 4
                       else args.variants)
    run_experiment(cfg, variants, tag=tag, folds=folds, seeds=seeds)


if __name__ == "__main__":
    main()
