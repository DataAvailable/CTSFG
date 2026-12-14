"""Two-stage training protocol.

Stage 1 (epochs 1..W): representation warm-up.  With SCL enabled the fused
representation is trained with the supervised contrastive loss.  With SCL
disabled (ablation A/C), the paper does not specify the warm-up objective, so
a temporary full-dimensional linear head provides a classification signal;
this head is discarded before stage 2.
Stage 2: PCA is fitted on the warm-up checkpoint (paper: end of epoch 30),
the final PCA-MLP head is trained with L = L_ce + beta*L_scl + gamma*L_reg.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import ExperimentConfig, VariantConfig
from .data.dataset import ClipDataset, collate_clips
from .data.sampling import PairBatchSampler
from .losses import supervised_contrastive_loss
from .metrics import confusion_matrix, macro_metrics
from .models.ctsfg import CTSFG


def make_train_loader(dataset: ClipDataset, cfg: ExperimentConfig,
                      sampler: PairBatchSampler) -> DataLoader:
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_clips,
                      num_workers=0)


def make_eval_loader(dataset: ClipDataset, cfg: ExperimentConfig) -> DataLoader:
    batch_size = max(8, 2 * cfg.train.batch_pairs)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      collate_fn=collate_clips, num_workers=0)


@torch.no_grad()
def evaluate_loader(model: CTSFG, loader: DataLoader, device: torch.device,
                    num_classes: int) -> Dict:
    model.eval()
    logits_all: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []
    alpha_all: List[np.ndarray] = []
    for batch in loader:
        static = batch["static"].to(device)
        dynamic = batch["dynamic"].to(device)
        out = model(static, dynamic, classify=True)
        logits_all.append(out["logits"].detach().cpu().numpy())
        labels_all.append(batch["label"].numpy())
        alpha_all.append(out["alpha"].detach().cpu().numpy())
    logits = np.concatenate(logits_all, axis=0)
    labels = np.concatenate(labels_all, axis=0)
    alpha = np.concatenate(alpha_all, axis=0)
    preds = logits.argmax(axis=1)
    cm = confusion_matrix(labels, preds, num_classes)
    metrics = macro_metrics(cm)
    metrics["alpha_static"] = float(alpha[:, 0].mean())
    metrics["alpha_dynamic"] = float(alpha[:, 1].mean())
    metrics["logits"] = logits
    metrics["labels"] = labels
    return metrics


@torch.no_grad()
def extract_representations(model: CTSFG, loader: DataLoader,
                            device: torch.device) -> Dict[str, np.ndarray]:
    model.eval()
    chunks: Dict[str, List[np.ndarray]] = {"static": [], "dynamic": [], "fused": [],
                                           "labels": [], "logits": []}
    for batch in loader:
        static = batch["static"].to(device)
        dynamic = batch["dynamic"].to(device)
        reps = model(static, dynamic, classify=model.pca_fitted)
        if reps.get("static") is not None:
            chunks["static"].append(reps["static"].detach().cpu().numpy())
        if reps.get("dynamic") is not None:
            chunks["dynamic"].append(reps["dynamic"].detach().cpu().numpy())
        chunks["fused"].append(reps["fused"].detach().cpu().numpy())
        chunks["labels"].append(batch["label"].numpy())
        if "logits" in reps:
            chunks["logits"].append(reps["logits"].detach().cpu().numpy())
    out: Dict[str, np.ndarray] = {}
    for k, v in chunks.items():
        out[k] = np.concatenate(v, axis=0) if v else np.empty((0,))
    return out


@dataclass
class TrainResult:
    model: CTSFG
    history: List[Dict]
    best_epoch: int
    best_val_f1: float
    pca_components: int
    train_seconds: float


class Trainer:
    def __init__(self, model: CTSFG, train_ds: ClipDataset, cfg: ExperimentConfig,
                 variant: VariantConfig, device: torch.device,
                 val_ds: Optional[ClipDataset] = None, log_prefix: str = ""):
        self.model = model.to(device)
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.cfg = cfg
        self.variant = variant
        self.device = device
        self.log_prefix = log_prefix
        labels = [r.class_id for r in train_ds.records]
        self.sampler = PairBatchSampler(labels, cfg.train.batch_pairs, seed=cfg.train.seed)
        self.train_loader = make_train_loader(train_ds, cfg, self.sampler)
        self.val_loader = make_eval_loader(val_ds, cfg) if val_ds is not None else None
        self.aux_head: Optional[nn.Linear] = None
        # The paper does not state the warm-up objective explicitly.  A pure
        # SCL objective collapses the randomly initialised dynamic encoder on
        # small datasets (all embeddings share one direction and the loss is
        # pinned at log(2n-1)), so a temporary full-dimensional CE head is
        # always used during warm-up and discarded before stage 2.
        self.aux_head = nn.Linear(cfg.model.hidden_dim, cfg.model.num_classes).to(device)
        self.history: List[Dict] = []

    # ------------------------------------------------------------------
    def _optimizer(self, include_aux: bool):
        params = list(self.model.parameters())
        if include_aux and self.aux_head is not None:
            params += list(self.aux_head.parameters())
        return torch.optim.Adam(params, lr=self.cfg.train.lr,
                                weight_decay=self.cfg.train.weight_decay)

    def _scheduler(self, optimizer):
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, self.cfg.train.lr_decay_every),
            gamma=self.cfg.train.lr_decay)

    # ------------------------------------------------------------------
    def _warmup_epoch(self, optimizer, epoch: int) -> Dict[str, float]:
        self.model.train()
        if self.aux_head is not None:
            self.aux_head.train()
        self.sampler.set_epoch(epoch)
        stats = {"loss": 0.0, "scl": 0.0, "aux_ce": 0.0, "n": 0}
        for batch in self.train_loader:
            static = batch["static"].to(self.device)
            dynamic = batch["dynamic"].to(self.device)
            labels = batch["label"].to(self.device)
            reps = self.model(static, dynamic, classify=False)
            aux_logits = self.aux_head(reps["fused"])
            aux_ce = torch.nn.functional.cross_entropy(aux_logits, labels)
            if self.variant.scl:
                scl = supervised_contrastive_loss(reps["fused"], labels,
                                                  self.cfg.train.temperature)
                loss = self.cfg.train.beta * scl + aux_ce
                stats["scl"] += float(scl.detach()) * static.shape[0]
            else:
                loss = aux_ce
            stats["aux_ce"] += float(aux_ce.detach()) * static.shape[0]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            optimizer.step()
            stats["loss"] += float(loss.detach()) * static.shape[0]
            stats["n"] += static.shape[0]
        n = max(1, stats["n"])
        return {k: v / n for k, v in stats.items() if k != "n"}

    def _joint_epoch(self, optimizer) -> Dict[str, float]:
        self.model.train()
        self.sampler.set_epoch(self.sampler.epoch + 1)
        stats = {"loss": 0.0, "ce": 0.0, "scl": 0.0, "reg": 0.0, "n": 0}
        for batch in self.train_loader:
            static = batch["static"].to(self.device)
            dynamic = batch["dynamic"].to(self.device)
            labels = batch["label"].to(self.device)
            out = self.model(static, dynamic, classify=True)
            ce = torch.nn.functional.cross_entropy(out["logits"], labels)
            scl = supervised_contrastive_loss(out["fused"], labels,
                                              self.cfg.train.temperature) \
                if self.variant.scl else out["logits"].new_zeros(())
            reg = (out["reduced"] ** 2).sum(dim=1).mean()
            loss = ce + self.cfg.train.beta * scl + self.cfg.train.gamma * reg
            if self.cfg.train.att_entropy > 0 and "alpha" in out:
                alpha = out["alpha"].clamp_min(1e-6)
                ent = -(alpha * alpha.log()).sum(dim=1).mean()
                loss = loss - self.cfg.train.att_entropy * ent
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            optimizer.step()
            bs = static.shape[0]
            for key, value in (("loss", loss), ("ce", ce), ("scl", scl), ("reg", reg)):
                stats[key] += float(value.detach()) * bs
            stats["n"] += bs
        n = max(1, stats["n"])
        return {k: v / n for k, v in stats.items() if k != "n"}

    # ------------------------------------------------------------------
    def _snapshot(self) -> Dict:
        return {
            "model": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
            "pca": {k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                    for k, v in self.model.classifier.pca.state_dict().items()},
            "pca_k": self.model.classifier.pca.n_components,
        }

    def _restore(self, snap: Dict) -> None:
        self.model.load_state_dict(snap["model"])
        self.model.classifier.pca.load_state_dict(snap["pca"])

    # ------------------------------------------------------------------
    def fit(self, max_epochs: Optional[int] = None, monitor: bool = True) -> TrainResult:
        t0 = time.time()
        cfg = self.cfg
        total_epochs = int(max_epochs or cfg.train.epochs)
        warmup = int(min(cfg.train.warmup_epochs, max(1, total_epochs // 3)))
        if total_epochs <= warmup:
            warmup = max(1, total_epochs // 3)

        optimizer = self._optimizer(include_aux=True)
        scheduler = self._scheduler(optimizer)
        print(f"{self.log_prefix} stage-1 warm-up: {warmup} epochs "
              f"(SCL={'on' if self.variant.scl else 'off'})")

        for epoch in range(1, warmup + 1):
            stats = self._warmup_epoch(optimizer, epoch)
            scheduler.step()
            self.history.append({"stage": 1, "epoch": epoch, **stats})
            if epoch == 1 or epoch % max(1, self.cfg.train.log_every) == 0:
                print(f"{self.log_prefix} [warm {epoch:03d}] "
                      f"loss={stats['loss']:.4f} scl={stats['scl']:.4f} "
                      f"aux_ce={stats['aux_ce']:.4f}")

        pca_k = self.model.fit_pca(make_eval_loader(self.train_ds, cfg))
        print(f"{self.log_prefix} PCA fitted on {len(self.train_ds)} clips: "
              f"{pca_k} components")

        optimizer = self._optimizer(include_aux=False)
        scheduler = self._scheduler(optimizer)
        best_f1, best_epoch, best_snap = -1.0, warmup, None
        bad_epochs = 0

        if monitor and self.val_loader is not None:
            initial = evaluate_loader(self.model, self.val_loader, self.device,
                                      cfg.model.num_classes)
            print(f"{self.log_prefix} [warm {warmup:03d}] val "
                  f"acc={initial['acc']*100:.2f} f1={initial['f1']*100:.2f}")

        for epoch in range(warmup + 1, total_epochs + 1):
            stats = self._joint_epoch(optimizer)
            scheduler.step()
            record = {"stage": 2, "epoch": epoch, **stats}
            if monitor and self.val_loader is not None:
                val = evaluate_loader(self.model, self.val_loader, self.device,
                                      cfg.model.num_classes)
                record.update({"val_acc": val["acc"], "val_f1": val["f1"],
                               "val_precision": val["precision"],
                               "val_recall": val["recall"],
                               "alpha_static": val["alpha_static"],
                               "alpha_dynamic": val["alpha_dynamic"]})
                if val["f1"] > best_f1 + 1e-6:
                    best_f1, best_epoch = val["f1"], epoch
                    best_snap = self._snapshot()
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                print(f"{self.log_prefix} [joint {epoch:03d}] loss={stats['loss']:.4f} "
                      f"ce={stats['ce']:.4f} scl={stats['scl']:.4f} reg={stats['reg']:.4f} "
                      f"| val acc={val['acc']*100:.2f} f1={val['f1']*100:.2f} "
                      f"a_s={val['alpha_static']:.2f}")
                if bad_epochs >= cfg.train.early_stop_patience:
                    print(f"{self.log_prefix} early stopping at epoch {epoch}")
                    break
            else:
                print(f"{self.log_prefix} [joint {epoch:03d}] loss={stats['loss']:.4f} "
                      f"ce={stats['ce']:.4f} scl={stats['scl']:.4f}")
            self.history.append(record)

        if best_snap is not None:
            self._restore(best_snap)
            print(f"{self.log_prefix} restored best epoch {best_epoch} "
                  f"(val f1={best_f1*100:.2f})")
        return TrainResult(self.model, self.history, best_epoch,
                           best_f1 if best_snap is not None else float("nan"),
                           pca_k, time.time() - t0)

    # ------------------------------------------------------------------
    def save(self, path: str, result: TrainResult, extra: Optional[Dict] = None) -> None:
        checkpoint = {
            "model": self.model.state_dict(),
            "pca": self.model.classifier.pca.state_dict(),
            "pca_k": self.model.classifier.pca.n_components,
            "config": self.cfg.to_dict(),
            "variant": self.variant.__dict__,
            "best_epoch": result.best_epoch,
            "best_val_f1": result.best_val_f1,
            "history": result.history,
            "extra": extra or {},
        }
        torch.save(checkpoint, path)


def load_model_checkpoint(path: str, cfg: ExperimentConfig,
                          variant: VariantConfig, device: torch.device) -> CTSFG:
    model = CTSFG(cfg.model, clip_frames=cfg.data.clip_frames,
                  patch_size=cfg.data.patch_size)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.classifier.pca.load_state_dict(ckpt["pca"])
    model.to(device)
    model.eval()
    return model


def probe_representations(train_reps: Dict[str, np.ndarray],
                          test_reps: Dict[str, np.ndarray],
                          num_classes: int) -> Dict[str, Dict[str, float]]:
    """Linear softmax probes on Fs, Fd and Fs_d (Table VIII analogue)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from .metrics import macro_auc

    results: Dict[str, Dict[str, float]] = {}
    for key in ("static", "dynamic", "fused"):
        if key not in train_reps or train_reps[key].size == 0:
            continue
        x_train, y_train = train_reps[key], train_reps["labels"]
        x_test, y_test = test_reps[key], test_reps["labels"]
        scaler = StandardScaler().fit(x_train)
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(scaler.transform(x_train), y_train)
        probs = clf.predict_proba(scaler.transform(x_test))
        pred = probs.argmax(axis=1)
        cm = confusion_matrix(y_test, pred, num_classes)
        metrics = macro_metrics(cm)
        metrics["auc"] = macro_auc(y_test, probs, num_classes)
        results[key] = {k: metrics[k] for k in ("acc", "precision", "recall", "f1", "auc")}
    return results
