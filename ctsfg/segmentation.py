"""U-Net inference wrapper with mask post-processing."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from .models.unet import UNet


class FabricSegmenter:
    def __init__(self, checkpoint: str | Path, device: torch.device,
                 input_size: int = 128, threshold: float = 0.5, base: int = 16):
        self.device = device
        self.input_size = input_size
        self.threshold = threshold
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        base = int(ckpt.get("base", base))
        self.model = UNet(base=base).to(device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

    @torch.no_grad()
    def _predict_probs(self, frames: np.ndarray) -> np.ndarray:
        # frames: N,H,W,3 uint8
        x = torch.from_numpy(frames.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
        if x.shape[-1] != self.input_size or x.shape[-2] != self.input_size:
            x = torch.nn.functional.interpolate(
                x, size=(self.input_size, self.input_size), mode="bilinear",
                align_corners=False)
        probs = []
        for start in range(0, x.shape[0], 16):
            logits = self.model(x[start:start + 16].to(self.device))
            probs.append(torch.sigmoid(logits).cpu().numpy()[:, 0])
        return np.concatenate(probs, axis=0)

    @staticmethod
    def _postprocess(prob: np.ndarray, threshold: float) -> np.ndarray:
        mask = (prob > threshold).astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num <= 1:
            return np.zeros_like(mask)
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest).astype(np.uint8)
        # fill internal holes
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, contours, -1, 1, -1)
        return filled

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        probs = self._predict_probs(frames)
        h, w = frames.shape[1:3]
        masks = []
        for prob in probs:
            if prob.shape != (h, w):
                prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
            masks.append(self._postprocess(prob, self.threshold))
        return np.stack(masks, axis=0)
