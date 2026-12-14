"""Train the small U-Net fabric segmenter on synthetic masks.

The paper uses a pretrained U-Net to crop the fabric region in the static
branch.  Here we pretrain a small U-Net on synthetic frames; the segmentation
target (fabric vs background) is independent of the fabric class labels.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctsfg.models.unet import UNet, dice_loss
from ctsfg.utils import configure_threads, save_json, set_seed


class SegDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, frame_idx = self.samples[idx]
        with np.load(path) as data:
            frame = data["frames"][frame_idx]
            mask = data["fabric_mask"]
        x = torch.from_numpy(frame.astype(np.float32) / 255.0).permute(2, 0, 1)
        y = torch.from_numpy(mask.astype(np.float32))[None]
        return x, y


def collect_samples(root: Path, videos, frames_per_video: int, rng: random.Random):
    samples = []
    for video in videos:
        n = int(video["num_frames"])
        picks = rng.sample(range(n), min(frames_per_video, n))
        for idx in picks:
            samples.append((root / video["path"], idx))
    return samples


def iou_dice(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
    pred = (pred > 0.5).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - inter
    iou = ((inter + eps) / (union + eps)).mean().item()
    dice = ((2 * inter + eps) / (pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps)).mean().item()
    return iou, dice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/synthetic")
    parser.add_argument("--out", default="checkpoints/seg_unet.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--frames-per-video", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    args = parser.parse_args()

    configure_threads(4)
    set_seed(args.seed)
    root = Path(args.data)
    with open(root / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    videos = manifest["videos"]
    rng = random.Random(args.seed)
    order = list(videos)
    rng.shuffle(order)
    n_val = max(1, int(len(order) * args.val_fraction))
    val_videos, train_videos = order[:n_val], order[n_val:]
    train_samples = collect_samples(root, train_videos, args.frames_per_video, rng)
    val_samples = collect_samples(root, val_videos, args.frames_per_video, rng)
    print(f"segmentation train frames={len(train_samples)} val frames={len(val_samples)}")

    train_loader = DataLoader(SegDataset(train_samples), batch_size=args.batch_size,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(SegDataset(val_samples), batch_size=args.batch_size,
                            shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(base=args.base).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = torch.nn.BCEWithLogitsLoss()

    best_iou = -1.0
    history = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = bce(logits, y) + dice_loss(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * x.shape[0]
        model.eval()
        ious, dices = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                prob = torch.sigmoid(model(x))
                iou, dice = iou_dice(prob, y)
                ious.append(iou)
                dices.append(dice)
        iou = float(np.mean(ious))
        dice = float(np.mean(dices))
        history.append({"epoch": epoch, "loss": total / max(1, len(train_samples)),
                        "val_iou": iou, "val_dice": dice})
        print(f"[seg {epoch:03d}] loss={total / max(1, len(train_samples)):.4f} "
              f"val IoU={iou:.4f} Dice={dice:.4f}")
        if iou > best_iou:
            best_iou = iou
            torch.save({"model": model.state_dict(), "base": args.base,
                        "epoch": epoch, "val_iou": iou}, out_path)
    save_json(out_path.with_suffix(".json"), {"history": history, "best_iou": best_iou,
                                             "frames": len(train_samples)})
    print(f"saved {out_path} (best IoU={best_iou:.4f})")


if __name__ == "__main__":
    main()
