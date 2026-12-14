#!/usr/bin/env python3
"""Plot training curves and confusion matrices from a run directory."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ctsfg.metrics import confusion_matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="main_v3")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    root = Path("results") / args.tag
    out = Path(args.out) if args.out else root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((root / "runs.json").read_text())
    runs = data["runs"]

    curves = {}
    log_path = Path("results") / "logs" / f"{args.tag}.log"
    if log_path.exists():
        pattern = re.compile(
            r"\[" + re.escape(args.tag) + r"/(?P<variant>[^/]+)/(?P<fold>F\d)/s\d+\] "
            r"\[joint (?P<epoch>\d+)\].*val acc=(?P<acc>[\d.]+) f1=(?P<f1>[\d.]+) "
            r"a_s=(?P<alpha>[\d.]+)")
        for line in log_path.read_text().splitlines():
            m = pattern.search(line)
            if m:
                key = f"{m.group('variant')}/{m.group('fold')}"
                curves.setdefault(key, []).append(
                    (int(m.group("epoch")), float(m.group("f1")),
                     float(m.group("alpha"))))

    plt.figure(figsize=(6, 4))
    for key, pts in curves.items():
        plt.plot([p[0] for p in pts], [p[1] * 100 for p in pts],
                 marker=".", label=key)
    plt.xlabel("epoch")
    plt.ylabel("inner-val macro-F1 (%)")
    plt.title("CTSFG inner-validation curves")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "val_f1_curves.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    for key, pts in curves.items():
        plt.plot([p[0] for p in pts], [p[2] for p in pts],
                 marker=".", label=key)
    plt.xlabel("epoch")
    plt.ylabel("alpha_static")
    plt.ylim(0, 1)
    plt.title("Attention weight on the static branch")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "alpha_curves.png", dpi=150)
    plt.close()

    total = None
    for pred_file in sorted((root / "predictions").glob("*.npz")):
        z = np.load(pred_file)
        cm = confusion_matrix(z["labels"], z["logits"].argmax(1), int(z["logits"].shape[1]))
        total = cm if total is None else total + cm
    if total is not None:
        plt.figure(figsize=(7, 6))
        plt.imshow(total, cmap="Blues")
        plt.colorbar(label="count")
        plt.xlabel("predicted class")
        plt.ylabel("true class")
        plt.title(f"CTSFG test confusion ({args.tag}, all folds)")
        plt.tight_layout()
        plt.savefig(out / "confusion_matrix.png", dpi=150)
        plt.close()
    print(f"[figures] wrote {out}")


if __name__ == "__main__":
    main()
