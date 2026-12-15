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
from hc18.dl.losses import ramanujan, soft_moments, total_loss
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


def _batch(arr: torch.Tensor, idx: np.ndarray, dev: torch.device) -> torch.Tensor:
    return arr[torch.from_numpy(idx)].to(dev, non_blocking=True).float().div_(255).unsqueeze(1)


def _shift(x: torch.Tensor, d: int) -> torch.Tensor:
    """Move the content d pixels right and down (zeros come in at the top and left)."""
    return F.pad(x, (d, 0, d, 0))[..., : x.shape[-2], : x.shape[-1]]


def _unshift(x: torch.Tensor, d: int) -> torch.Tensor:
    return F.pad(x, (0, d, 0, d))[..., d:, d:]


def member_hc_px(prob: torch.Tensor, threshold: float) -> torch.Tensor:
    """(B,) HC in network pixels of each thresholded map (moments, no region cleaning)."""
    return ramanujan(*soft_moments((prob >= threshold).float()).axes())


@torch.no_grad()
def predict_net(models: list[torch.nn.Module], images: torch.Tensor, idx: np.ndarray,
                dev: torch.device, tta: bool, batch_size: int = 8,
                mm: np.ndarray | None = None, unc_shifts: list[int] | None = None,
                threshold: float = 0.5):  # fmt: skip
    """Yield (indices, probabilities (B, H, W) on ``dev``, member HC (B, K) or None).

    The probability is averaged over models and, with ``tta``, horizontal flips. With
    ``unc_shifts`` (a list, possibly empty) the HC of every member (each model and flip, plus
    each model on inputs shifted by the listed pixels) is also returned, for the uncertainty:
    the shifted members are not part of the average, so they do not change the prediction.
    ``mm`` (N,) mm per network pixel is passed to models that use it (``model.film_ps``)."""
    amp = dev.type == "cuda"
    for start in range(0, len(idx), batch_size):
        part = idx[start : start + batch_size]
        x = _batch(images, part, dev)
        scale = None if mm is None else torch.as_tensor(mm[part], device=dev, dtype=torch.float32)
        prob = torch.zeros_like(x)
        members = []
        n = 0
        for m in models:
            views = [(x, False), (x.flip(-1), True)] if tta else [(x, False)]
            for xv, flipped in views:
                with torch.autocast(device_type=dev.type, enabled=amp):
                    p = torch.sigmoid(m(xv, scale)[:, :1].float())
                p = p.flip(-1) if flipped else p
                prob += p
                n += 1
                if unc_shifts is not None:
                    members.append(p)
            for d in unc_shifts or []:
                if d > 0:
                    with torch.autocast(device_type=dev.type, enabled=amp):
                        p = torch.sigmoid(m(_shift(x, d), scale)[:, :1].float())
                    members.append(_unshift(p, d))
        hc_members = None
        if unc_shifts is not None:
            hc_members = torch.stack([member_hc_px(p, threshold) for p in members], dim=1)
        yield part, (prob / n)[:, 0], hc_members


def val_dice(model, images, masks, idx, dev, threshold: float, mm=None) -> float:
    model.eval()
    scores = []
    for part, prob, _ in predict_net([model], images, idx, dev, tta=False, mm=mm):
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
    mm_net = data.mm_per_network_px()
    mm_net_t = torch.from_numpy(mm_net).to(dev)
    mm_ref = float(mm_net[tr].mean())
    loss_cfg = getattr(cfg, "loss", None)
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
        losses, parts_sum = [], {}
        for i in range(steps):
            idx = perm[i * bs : (i + 1) * bs]
            x, y, zoom = augment(_batch(images, idx, dev), _batch(masks, idx, dev), cfg.augment,
                                 gen, return_zoom=True)  # fmt: skip
            mm = mm_net_t[torch.from_numpy(idx).to(dev)] / zoom  # mm per pixel after the zoom
            with torch.autocast(device_type=dev.type, enabled=amp):
                out_net = model(x, mm)
            loss, parts = total_loss(out_net.float(), y, mm, loss_cfg, epoch, mm_ref)
            for k, v in parts.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + v
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        row = {"epoch": epoch + 1, "loss": float(np.mean(losses)),
               "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0}  # fmt: skip
        if len(parts_sum) > 1:  # loss terms beyond the base BCE + Dice
            row.update({f"loss_{k}": v / steps for k, v in parts_sum.items()})
        last = epoch + 1 == tc.epochs
        if (epoch + 1) % tc.val_every == 0 or last:
            row["val_dice"] = val_dice(model, images, masks, va, dev, cfg.predict.threshold,
                                       mm_net)  # fmt: skip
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
    """Yield (i, Measurement, seconds, uncertainty columns) for the images ``idx``."""
    pc = cfg.predict
    shifts = (
        list(getattr(pc, "uncertainty_shifts", [])) if getattr(pc, "uncertainty", False) else None
    )
    mm_net = data.mm_per_network_px()
    t0 = time.time()
    for part, prob, hc_members in predict_net(models, torch.from_numpy(data.images), idx, dev,
                                              tta=bool(pc.tta_hflip), mm=mm_net,
                                              unc_shifts=shifts, threshold=pc.threshold):  # fmt: skip
        per = (time.time() - t0) / len(part)
        for j, i in enumerate(part):
            p = to_original(prob[j], data.letterbox(i)).cpu().numpy()
            m = measure(p, float(data.pixel_size[i]), cfg.measure, pc.threshold)
            unc = {}
            if hc_members is not None:
                hcs = hc_members[j].cpu().numpy() * mm_net[i]
                unc = {"hc_std_mm": float(hcs.std()), "hc_range_mm": float(np.ptp(hcs)),
                       "n_members": len(hcs)}  # fmt: skip
            yield i, m, per, unc
        t0 = time.time()


def evaluate_fold(cfg, run_dir: Path, fold: int, data: Cached, splits: pd.DataFrame) -> None:
    path = run_dir / f"fold{fold}" / "oof.csv"
    if path.exists():
        return
    dev = device()
    _, va = fold_indices(data, splits, fold)
    models = load_models(cfg, run_dir, [fold], dev)
    rows = []
    for i, m, sec, unc in measure_rows(cfg, data, models, va, dev):
        h, w = (int(v) for v in data.shapes[i])
        px = float(data.pixel_size[i])
        gt = Ellipse(*(float(v) for v in data.gt[i]))
        e = m.ellipse
        rows.append({
            "filename": data.filenames[i], "fold": fold, "method": m.method, "review": m.review,
            "failed_checks": "+".join(m.failed_checks), "region_dice": m.region_dice,
            "pred_cx": e.cx, "pred_cy": e.cy, "pred_a": e.a, "pred_b": e.b, "pred_theta": e.theta,
            **image_metrics(e, gt, (h, w), px, float(data.hc_mm[i]), cfg.failure_mm),
            "runtime_s": sec, **unc,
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
    for i, m, _, unc in measure_rows(cfg, data, models, np.arange(len(data.filenames)), dev):
        px = float(data.pixel_size[i])
        rows.append(submission_row(str(data.filenames[i]), m.ellipse, px))
        details.append({"filename": data.filenames[i], "method": m.method, "review": m.review,
                        "failed_checks": "+".join(m.failed_checks),
                        "hc_mm": hc_mm(m.ellipse, px), **unc})  # fmt: skip
    sub = pd.DataFrame(rows, columns=COLUMNS).sort_values("filename")
    write_csv_atomic(sub, out_csv)
    write_csv_atomic(pd.DataFrame(details), out_csv.with_name(out_csv.stem + "_details.csv"))
    return out_csv
