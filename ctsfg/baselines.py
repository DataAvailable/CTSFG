"""Baseline models compared in RQ1: SVM, LSTM, CNN+LSTM and a 3-layer GCN.

These are compact re-implementations on whole-ROI frame sequences (not the
max-gradient patch construction), using the same source-video-disjoint wind
folds and clip-level evaluation as CTSFG.  ``Peng et al.`` (GraphSAGE +
BiGRU-attention) is not re-implemented; GCN3 is the graph baseline.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset

from .data.dataset import ClipRecord, VideoStore
from .data.preprocess import crop_and_resize, mask_to_bbox
from .metrics import confusion_matrix, macro_metrics
from .utils import set_seed


class FeatureBank:
    """Precomputed static (32x32 RGB) and dynamic (T x 24 x 24 gray) clips."""

    def __init__(self, records: Sequence[ClipRecord], root: str, clip_frames: int = 16,
                 sample_interval: int = 2, store: VideoStore | None = None):
        self.items: Dict[int, Dict[str, np.ndarray]] = {}
        store = store or VideoStore(root)
        static_offset = clip_frames // 2 - 1
        for rec in records:
            video = store.get(rec.path)
            frames = video["frames"]
            static_idx = rec.start + static_offset * sample_interval
            mask = video["fabric_mask"]
            box = mask_to_bbox(mask, 0.04) or (0, 0, frames.shape[2], frames.shape[1])
            static = crop_and_resize(frames[static_idx], box, 32)
            idxs = [rec.start + i * sample_interval for i in range(clip_frames)]
            dyn = []
            for idx in idxs:
                gray = cv2.cvtColor(frames[idx], cv2.COLOR_RGB2GRAY)
                gray = cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA)
                dyn.append(gray.astype(np.float32) / 255.0)
            self.items[rec.clip_id] = {
                "static": static.astype(np.float32) / 255.0,
                "dynamic": np.stack(dyn, axis=0),
            }


class BaselineDataset(Dataset):
    def __init__(self, records: Sequence[ClipRecord], bank: FeatureBank):
        self.records = list(records)
        self.bank = bank

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        rec = self.records[index]
        item = self.bank.items[rec.clip_id]
        static = torch.from_numpy(item["static"]).permute(2, 0, 1)
        dyn = torch.from_numpy(item["dynamic"])[:, None]
        return {"static": static, "dynamic": dyn,
                "label": torch.tensor(rec.class_id, dtype=torch.long)}


def collate(batch):
    return {
        "static": torch.stack([b["static"] for b in batch]),
        "dynamic": torch.stack([b["dynamic"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
    }


class LSTMBaseline(nn.Module):
    def __init__(self, num_classes=12, input_dim=24 * 24, hidden=64):
        super().__init__()
        self.proj = nn.Linear(input_dim, 64)
        self.lstm = nn.LSTM(64, hidden, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, dynamic, static=None):
        b, t = dynamic.shape[:2]
        x = dynamic.flatten(2)
        x = torch.relu(self.proj(x))
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1]))


class FrameCNN(nn.Module):
    def __init__(self, in_ch=1, width=16, out_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, 2, 1), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, width * 2, 3, 2, 1), nn.BatchNorm2d(width * 2), nn.ReLU(inplace=True),
            nn.Conv2d(width * 2, out_dim, 3, 2, 1), nn.BatchNorm2d(out_dim), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x):
        return self.net(x).flatten(1)


class CNNLSTMBaseline(nn.Module):
    def __init__(self, num_classes=12, hidden=96):
        super().__init__()
        self.frame = FrameCNN(in_ch=1, out_dim=64)
        self.lstm = nn.LSTM(64, hidden, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, dynamic, static=None):
        b, t, c, h, w = dynamic.shape
        feats = self.frame(dynamic.reshape(b * t, c, h, w)).reshape(b, t, -1)
        out, _ = self.lstm(feats)
        return self.fc(self.drop(out[:, -1]))


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        return torch.relu(self.linear(torch.bmm(adj, x)))


class GCN3Baseline(nn.Module):
    def __init__(self, num_classes=12, hidden=64, nodes=16):
        super().__init__()
        self.frame = FrameCNN(in_ch=1, out_dim=64)
        self.gcn1 = GCNLayer(64, hidden)
        self.gcn2 = GCNLayer(hidden, hidden)
        self.gcn3 = GCNLayer(hidden, hidden)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden, num_classes)
        adj = torch.eye(nodes)
        for i in range(nodes - 1):
            adj[i, i + 1] = 1.0
            adj[i + 1, i] = 1.0
        deg = adj.sum(dim=1, keepdim=True).clamp_min(1)
        adj = adj / deg
        self.register_buffer("adj", adj)

    def forward(self, dynamic, static=None):
        b, t, c, h, w = dynamic.shape
        x = self.frame(dynamic.reshape(b * t, c, h, w)).reshape(b, t, -1)
        adj = self.adj.unsqueeze(0).expand(b, -1, -1)
        x = self.gcn1(x, adj)
        x = self.gcn2(x, adj)
        x = self.gcn3(x, adj)
        return self.fc(self.drop(x.mean(dim=1)))


class SVMBaseline:
    def __init__(self, num_classes: int = 12):
        self.num_classes = num_classes
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=min(48, num_classes * 4), random_state=0)
        self.clf = SVC(C=1.0, kernel="rbf", gamma="scale")

    @staticmethod
    def features(batch: Dict[str, torch.Tensor]) -> np.ndarray:
        static = batch["static"].numpy()
        dynamic = batch["dynamic"].numpy()[:, :, 0]
        feats = []
        for s, d in zip(static, dynamic):
            small = cv2.resize(s.transpose(1, 2, 0), (12, 12), interpolation=cv2.INTER_AREA).reshape(-1)
            mean_img = d.mean(axis=0)
            std_img = d.std(axis=0)
            mean_small = cv2.resize(mean_img, (10, 10), interpolation=cv2.INTER_AREA).reshape(-1)
            std_small = cv2.resize(std_img, (10, 10), interpolation=cv2.INTER_AREA).reshape(-1)
            energies = []
            for frame in d:
                gx = cv2.Sobel(frame, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(frame, cv2.CV_32F, 0, 1, ksize=3)
                energies.append(float(np.abs(gx).mean() + np.abs(gy).mean()))
            energies = np.asarray(energies, dtype=np.float32)
            feats.append(np.concatenate([small, mean_small, std_small,
                                         energies.mean(keepdims=True),
                                         energies.std(keepdims=True)]))
        return np.stack(feats)

    def fit(self, loader):
        xs, ys = [], []
        for batch in loader:
            xs.append(self.features(batch))
            ys.append(batch["label"].numpy())
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        z = self.pca.fit_transform(self.scaler.fit_transform(x))
        self.clf.fit(z, y)

    def predict(self, loader):
        xs, ys = [], []
        for batch in loader:
            xs.append(self.features(batch))
            ys.append(batch["label"].numpy())
        z = self.pca.transform(self.scaler.transform(np.concatenate(xs)))
        return self.clf.predict(z), np.concatenate(ys)

    def score(self, loader) -> np.ndarray:
        z = self.pca.transform(self.scaler.transform(self.features_from_loader(loader)))
        return self.clf.decision_function(z)

    def features_from_loader(self, loader):
        return np.concatenate([self.features(b) for b in loader])


@dataclass
class BaselineResult:
    model: object
    best_epoch: int
    best_val_f1: float
    history: List[Dict]
    seconds: float


def train_neural_baseline(model: nn.Module, train_loader, val_loader, epochs: int,
                          device, lr: float = 1e-3, patience: int = 6,
                          num_classes: int = 12, max_epochs: int | None = None,
                          monitor: bool = True) -> BaselineResult:
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_f1, best_epoch, best_state = -1.0, 0, None
    bad = 0
    history = []
    t0 = time.time()
    total = int(max_epochs or epochs)
    for epoch in range(1, total + 1):
        model.train()
        total_loss = 0.0
        n = 0
        for batch in train_loader:
            dynamic = batch["dynamic"].to(device)
            static = batch["static"].to(device)
            labels = batch["label"].to(device)
            logits = model(dynamic, static)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += float(loss.detach()) * labels.shape[0]
            n += labels.shape[0]
        history.append({"epoch": epoch, "loss": total_loss / max(1, n)})
        if monitor and val_loader is not None:
            metrics = evaluate_baseline(model, val_loader, device, num_classes)
            history[-1].update({"val_f1": metrics["f1"], "val_acc": metrics["acc"]})
            print(f"  [base {epoch:03d}] loss={history[-1]['loss']:.4f} "
                  f"val acc={metrics['acc']*100:.2f} f1={metrics['f1']*100:.2f}")
            if metrics["f1"] > best_f1 + 1e-6:
                best_f1, best_epoch = metrics["f1"], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return BaselineResult(model, best_epoch or total, best_f1, history, time.time() - t0)


@torch.no_grad()
def evaluate_baseline(model, loader, device, num_classes: int) -> Dict:
    model.eval()
    logits_all, labels_all = [], []
    for batch in loader:
        dynamic = batch["dynamic"].to(device)
        static = batch["static"].to(device)
        logits = model(dynamic, static)
        logits_all.append(logits.detach().cpu().numpy())
        labels_all.append(batch["label"].numpy())
    logits = np.concatenate(logits_all)
    labels = np.concatenate(labels_all)
    cm = confusion_matrix(labels, logits.argmax(1), num_classes)
    metrics = macro_metrics(cm)
    metrics["logits"] = logits
    metrics["labels"] = labels
    return metrics


def train_svm_baseline(train_loader, val_loader, test_loader, num_classes: int,
                       seed: int = 0) -> BaselineResult:
    best = None
    best_f1 = -1.0
    history = []
    t0 = time.time()
    for C in (0.3, 1.0, 3.0):
        model = SVMBaseline(num_classes)
        model.clf.set_params(C=C)
        model.fit(train_loader)
        pred, labels = model.predict(val_loader)
        metrics = macro_metrics(confusion_matrix(labels, pred, num_classes))
        history.append({"C": C, "val_f1": metrics["f1"]})
        print(f"  [svm C={C}] val f1={metrics['f1']*100:.2f}")
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best = model
    return BaselineResult(best, 0, best_f1, history, time.time() - t0)
