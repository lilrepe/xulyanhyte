"""Training per fold (resumable), out-of-fold evaluation and test-set prediction.

Files of a run, under ``<runs>/<run_name>/``:

    fold<k>/last.pt       resumable state (model, optimiser, scheduler, epoch); removed at the end
    fold<k>/final.pt      weights after the last epoch
    fold<k>/history.csv   loss, learning rate and validation Dice per epoch
    fold<k>/oof.csv       per-image results on the held-out fold (hc18.eval metrics)

Every file is written to ``*.tmp`` first and then renamed, so a disconnect never leaves a
half-written checkpoint. Running the same command again continues where it stopped.
"""

from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from hc18.dl.augment import augment
from hc18.dl.config import Cfg
from hc18.dl.data import Cached, to_original
from hc18.dl.measure import hc_mm, measure
from hc18.dl.model import build_model
from hc18.eval.metrics import image_metrics
from hc18.geometry.ellipse_fit import Ellipse

log = logging.getLogger(__name__)


class BudgetExceeded(Exception):
    """Stopped cleanly before the session limit; run the same command again to continue."""


class Budget:
    def __init__(self, minutes: float):
        self.deadline = time.monotonic() + minutes * 60 if minutes > 0 else math.inf

    def check(self) -> None:
        if time.monotonic() > self.deadline:
            raise BudgetExceeded


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_atomic(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def fold_indices(data: Cached, splits: pd.DataFrame, fold: int) -> tuple[np.ndarray, np.ndarray]:
    fold_of = splits.set_index("filename").fold.reindex(data.filenames).to_numpy()
    if np.isnan(fold_of.astype(float)).any():
        raise ValueError("some training images are missing from the split file")
    return np.flatnonzero(fold_of != fold), np.flatnonzero(fold_of == fold)


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    soft_dice = (2 * inter + 1) / (p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1)
    return bce + (1 - soft_dice).mean()


def _batch(arr: torch.Tensor, idx: np.ndarray, dev: torch.device) -> torch.Tensor:
    return arr[torch.from_numpy(idx)].to(dev, non_blocking=True).float().div_(255).unsqueeze(1)


@torch.no_grad()
def predict_net(models: list[torch.nn.Module], images: torch.Tensor, idx: np.ndarray,
                dev: torch.device, tta: bool, batch_size: int = 8):  # fmt: skip
    """Yield (indices, probabilities (B, H, W) on ``dev``), averaged over models and flips."""
    amp = dev.type == "cuda"
    for start in range(0, len(idx), batch_size):
        part = idx[start : start + batch_size]
        x = _batch(images, part, dev)
        prob = torch.zeros_like(x)
        n = 0
        for m in models:
            with torch.autocast(device_type=dev.type, enabled=amp):
                prob += torch.sigmoid(m(x).float())
                n += 1
                if tta:
                    prob += torch.sigmoid(m(x.flip(-1)).float()).flip(-1)
                    n += 1
        yield part, (prob / n)[:, 0]


def val_dice(model, images, masks, idx, dev, threshold: float) -> float:
    model.eval()
    scores = []
    for part, prob in predict_net([model], images, idx, dev, tta=False):
        gt = _batch(masks, part, dev)[:, 0] >= 0.5
        pred = prob >= threshold
        inter = (pred & gt).sum(dim=(1, 2)).float()
        scores += (2 * inter / (pred.sum(dim=(1, 2)) + gt.sum(dim=(1, 2))).clamp(min=1)).tolist()
    model.train()
    return float(np.mean(scores))


def train_fold(cfg, run_dir: Path, fold: int, data: Cached, splits: pd.DataFrame,
               budget: Budget) -> None:  # fmt: skip
    out = run_dir / f"fold{fold}"
    if (out / "final.pt").exists():
        log.info("fold %d: already trained", fold)
        return
    dev = device()
    tc = cfg.train
    tr, va = fold_indices(data, splits, fold)
    images, masks = torch.from_numpy(data.images), torch.from_numpy(data.masks)
    if dev.type == "cuda":
        images, masks = images.pin_memory(), masks.pin_memory()
        torch.backends.cudnn.benchmark = True

    torch.manual_seed(cfg.seed + fold)
    model = build_model(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    bs = min(tc.batch_size, len(tr))
    steps = max(1, len(tr) // bs)
    total, warm = tc.epochs * steps, max(1, int(tc.warmup_epochs * steps))

    def lr_factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    amp = bool(tc.amp) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, history = 0, []
    if (out / "last.pt").exists():
        state = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        start, history = state["epoch"], state["history"]
        log.info("fold %d: resuming after epoch %d", fold, start)

    log.info("fold %d: %d train / %d val images, %d steps/epoch, device %s",
             fold, len(tr), len(va), steps, dev)  # fmt: skip
    gen = torch.Generator(device=dev)
    model.train()
    for epoch in range(start, tc.epochs):
        budget.check()
        t0 = time.time()
        # Seeded per epoch, so a resumed run sees the same batches as an uninterrupted one.
        rng = np.random.default_rng([cfg.seed, fold, epoch])
        gen.manual_seed(int(rng.integers(2**31)))
        perm = rng.permutation(tr)
        losses = []
        for i in range(steps):
            idx = perm[i * bs : (i + 1) * bs]
            x, y = augment(_batch(images, idx, dev), _batch(masks, idx, dev), cfg.augment, gen)
            with torch.autocast(device_type=dev.type, enabled=amp):
                logits = model(x)
            loss = bce_dice_loss(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        row = {"epoch": epoch + 1, "loss": float(np.mean(losses)),
               "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0}  # fmt: skip
        last = epoch + 1 == tc.epochs
        if (epoch + 1) % tc.val_every == 0 or last:
            row["val_dice"] = val_dice(model, images, masks, va, dev, cfg.predict.threshold)
        history.append(row)
        log.info("fold %d epoch %3d/%d  %s", fold, epoch + 1, tc.epochs,
                 "  ".join(f"{k} {v:.4g}" for k, v in row.items() if k != "epoch"))  # fmt: skip
        write_csv_atomic(pd.DataFrame(history), out / "history.csv")
        if (epoch + 1) % tc.ckpt_every == 0 and not last:
            save_atomic({"model": model.state_dict(), "opt": opt.state_dict(),
                         "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                         "epoch": epoch + 1, "history": history}, out / "last.pt")  # fmt: skip
    save_atomic(model.state_dict(), out / "final.pt")
    (out / "last.pt").unlink(missing_ok=True)
    log.info("fold %d: done", fold)


def load_models(cfg, run_dir: Path, folds: list[int], dev: torch.device) -> list[torch.nn.Module]:
    models = []
    for k in folds:
        path = run_dir / f"fold{k}" / "final.pt"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: train fold {k} first")
        m = build_model(Cfg({**cfg, "model": {**cfg["model"], "pretrained": False}})).to(dev)
        m.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
        models.append(m.eval())
    return models


def measure_rows(cfg, data: Cached, models, idx: np.ndarray, dev: torch.device):
    """Yield (i, Measurement, seconds) for the images ``idx`` of ``data``."""
    t0 = time.time()
    for part, prob in predict_net(models, torch.from_numpy(data.images), idx, dev,
                                  tta=bool(cfg.predict.tta_hflip)):  # fmt: skip
        per = (time.time() - t0) / len(part)
        for j, i in enumerate(part):
            p = to_original(prob[j], data.letterbox(i)).cpu().numpy()
            m = measure(p, float(data.pixel_size[i]), cfg.measure, cfg.predict.threshold)
            yield i, m, per
        t0 = time.time()


def evaluate_fold(cfg, run_dir: Path, fold: int, data: Cached, splits: pd.DataFrame) -> None:
    path = run_dir / f"fold{fold}" / "oof.csv"
    if path.exists():
        return
    dev = device()
    _, va = fold_indices(data, splits, fold)
    models = load_models(cfg, run_dir, [fold], dev)
    rows = []
    for i, m, sec in measure_rows(cfg, data, models, va, dev):
        h, w = (int(v) for v in data.shapes[i])
        px = float(data.pixel_size[i])
        gt = Ellipse(*(float(v) for v in data.gt[i]))
        e = m.ellipse
        rows.append({
            "filename": data.filenames[i], "fold": fold, "method": m.method, "review": m.review,
            "failed_checks": "+".join(m.failed_checks), "region_dice": m.region_dice,
            "pred_cx": e.cx, "pred_cy": e.cy, "pred_a": e.a, "pred_b": e.b, "pred_theta": e.theta,
            **image_metrics(e, gt, (h, w), px, float(data.hc_mm[i]), cfg.failure_mm),
            "runtime_s": sec,
        })  # fmt: skip
    write_csv_atomic(pd.DataFrame(rows), path)
    log.info(
        "fold %d: OOF ADF %.2f mm on %d images", fold, pd.DataFrame(rows).adf_mm.mean(), len(rows)
    )


def predict_test(cfg, run_dir: Path, folds: list[int], data: Cached, out_csv: Path) -> Path:
    from hc18.eval.submission import COLUMNS, submission_row

    dev = device()
    models = load_models(cfg, run_dir, folds, dev)
    rows, details = [], []
    for i, m, _ in measure_rows(cfg, data, models, np.arange(len(data.filenames)), dev):
        px = float(data.pixel_size[i])
        rows.append(submission_row(str(data.filenames[i]), m.ellipse, px))
        details.append({"filename": data.filenames[i], "method": m.method, "review": m.review,
                        "failed_checks": "+".join(m.failed_checks),
                        "hc_mm": hc_mm(m.ellipse, px)})  # fmt: skip
    sub = pd.DataFrame(rows, columns=COLUMNS).sort_values("filename")
    write_csv_atomic(sub, out_csv)
    write_csv_atomic(pd.DataFrame(details), out_csv.with_name(out_csv.stem + "_details.csv"))
    return out_csv
