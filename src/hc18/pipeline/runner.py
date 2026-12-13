"""Stage-wise, resumable pipeline.

Stages and their units (each unit = one file, written atomically, skipped if it exists):

    samples   state/samples-<k>/<image>.npz        training pixels of one image
    model     state/model-<k>/fold<f>.joblib       pixel classifier of one CV fold
    probmap   state/probmap-<k>/{oof,test}/<image>.png   skull probability map (uint8)
    geometry  state/geometry-<k>/{oof,test}/<image>.json fitted ellipse + diagnostics
    eval      state/eval-<run_id>/fold<f>.csv, per_image.csv, summary.json

Each stage directory is mirrored to a W&B artifact (see tracking/artifact_sync.py), so a
run interrupted on one machine/account continues on another with the same command.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from hc18.data.annotations import gt_ellipse
from hc18.data.dataset import ORIG_SHAPE, load_index, read_gray, to_working
from hc18.eval.aggregate import summarize
from hc18.eval.metrics import image_metrics
from hc18.eval.submission import submission_row, write_submission
from hc18.features import compute_features
from hc18.geometry.ellipse_fit import Ellipse
from hc18.geometry.select import measure
from hc18.pipeline.keys import run_id as make_run_id
from hc18.pipeline.keys import stage_keys, stage_names
from hc18.pixelclf.models import make_classifier
from hc18.pixelclf.sampling import sample_pixels
from hc18.preprocess import preprocess
from hc18.tracking.artifact_sync import Syncer
from hc18.tracking.wb import init_run
from hc18.utils.budget import Budget, BudgetExceeded
from hc18.utils.hashing import stable_hash
from hc18.utils.io import (
    atomic_path,
    dump_joblib,
    read_json,
    read_png,
    write_json,
    write_npz,
    write_png,
)
from hc18.utils.paths import Paths

log = logging.getLogger(__name__)
EXIT_BUDGET = 3  # exit code meaning "stopped cleanly, run the same command again to continue"


# --------------------------------------------------------------------------------------
# Per-image units (top-level functions so joblib can run them in worker processes)
# --------------------------------------------------------------------------------------
def _seed(*parts) -> int:
    return int(stable_hash(*parts, length=8), 16)


def _mm_per_px_work(row, cfg) -> float:
    return float(row["pixel_size_mm"]) / cfg.data.scale


def working_image(row, cfg) -> np.ndarray:
    """Original image -> working resolution -> preprocessing."""
    return preprocess(to_working(read_gray(row["image_path"]), cfg.data.scale), cfg.preprocess)


def unit_samples(row, cfg, out: Path) -> None:
    img = working_image(row, cfg)
    feats, names = compute_features(img, _mm_per_px_work(row, cfg), cfg.features)
    gt = gt_ellipse(row["annot_path"]).resampled(cfg.data.scale)
    rng = np.random.default_rng(_seed(cfg.run.seed, row["filename"]))
    X, y = sample_pixels(feats, gt, cfg.sampling, rng)
    write_npz(out, X=X, y=y, names=np.array(names))


_MODELS: dict[str, object] = {}


def _load_model(path: str):
    if path not in _MODELS:
        import joblib

        m = joblib.load(path)
        if "n_jobs" in m.get_params():
            m.set_params(n_jobs=1)  # parallelism comes from joblib over images
        _MODELS[path] = m
    return _MODELS[path]


def unit_probmap(row, cfg, model_paths: list[str], out: Path) -> None:
    img = working_image(row, cfg)
    feats, _ = compute_features(img, _mm_per_px_work(row, cfg), cfg.features)
    X = feats.reshape(-1, feats.shape[-1])
    p = np.mean([_load_model(mp).predict_proba(X)[:, 1] for mp in model_paths], axis=0)
    write_png(out, np.round(p.reshape(img.shape) * 255).astype(np.uint8))


def unit_geometry(row, cfg, prob_path: Path, out: Path) -> None:
    t0 = time.perf_counter()
    prob = read_png(prob_path).astype(np.float32) / 255.0
    m = measure(
        prob, _mm_per_px_work(row, cfg), cfg.geometry, seed=_seed(cfg.run.seed, row["filename"])
    )
    write_json(
        out,
        {
            "filename": row["filename"],
            "ellipse": m.ellipse.resampled(1.0 / cfg.data.scale).to_dict(),  # original pixels
            "score": m.score,
            "support": m.support,
            "inlier_frac": m.inlier_frac,
            "n_candidates": m.n_candidates,
            "fallback": m.fallback,
            "runtime_s": time.perf_counter() - t0,
        },
    )


def _stem(filename: str) -> str:
    return Path(filename).stem


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
@dataclass
class Ctx:
    cfg: object
    paths: Paths
    keys: dict[str, str]
    run_id: str
    budget: Budget
    syncer: Syncer
    run: object = None
    stats: Counter = field(default_factory=Counter)
    _pulled: set = field(default_factory=set)

    def stage_dir(self, stage: str) -> Path:
        return self.paths.state / stage_names(self.keys, self.run_id)[stage]

    def pulled(self, stage: str) -> Path:
        """Stage directory, after fetching its remote W&B copy once per process."""
        d = self.stage_dir(stage)
        if d.name not in self._pulled:
            self.syncer.pull(d)
            self._pulled.add(d.name)
        return d


def resolve_ids(cfg) -> tuple[Paths, pd.DataFrame, dict[str, str], str]:
    """Paths, split table, stage keys and run id of a config, without starting W&B."""
    paths = Paths.from_cfg(cfg.paths)
    if not paths.splits.exists():
        raise FileNotFoundError(f"{paths.splits} missing: run scripts/make_splits.sh")
    splits = pd.read_csv(paths.splits)
    keys = stage_keys(cfg, stable_hash(splits.to_csv(index=False), length=16))
    return paths, splits, keys, make_run_id(keys, cfg)


def setup(cfg, job_type: str) -> tuple[Ctx, pd.DataFrame]:
    paths, splits, keys, rid = resolve_ids(cfg)
    run = init_run(cfg, rid, job_type)
    ctx = Ctx(cfg, paths, keys, rid, Budget(cfg.run.time_budget_min),
              Syncer(run, cfg.sync.enabled, cfg.sync.interval_min), run)  # fmt: skip
    log.info("run_id=%s keys=%s", rid, {k: v[:16] for k, v in keys.items()})
    return ctx, splits


def _run_units(
    ctx: Ctx, stage_dir: Path, todo: list[tuple[Path, object, tuple]], desc: str
) -> None:
    """Run the missing units in chunks; between chunks check the time budget and sync."""
    pending = [t for t in todo if not t[0].exists()]
    log.info("%-9s %4d/%d units to compute", desc, len(pending), len(todo))
    size = ctx.cfg.run.chunk_size
    for i in range(0, len(pending), size):
        ctx.budget.check()
        chunk = pending[i : i + size]
        Parallel(n_jobs=ctx.cfg.run.n_jobs)(delayed(fn)(*args, out) for out, fn, args in chunk)
        ctx.stats[desc] += len(chunk)
        ctx.syncer.maybe_push(stage_dir)
        log.info("%-9s %4d/%d done", desc, min(i + size, len(pending)), len(pending))
    ctx.syncer.push(stage_dir)


def train_index(ctx: Ctx, splits: pd.DataFrame) -> pd.DataFrame:
    idx = load_index(ctx.paths.raw, "train").merge(splits, on="filename", validate="1:1")
    n = ctx.cfg.run.max_images_per_fold
    return idx.groupby("fold", group_keys=False).head(n) if n else idx


def ensure_samples(ctx: Ctx, rows: pd.DataFrame) -> Path:
    d = ctx.pulled("samples")
    todo = [
        (d / f"{_stem(r.filename)}.npz", unit_samples, (r._asdict(), ctx.cfg))
        for r in rows.itertuples()
    ]
    _run_units(ctx, d, todo, "samples")
    return d


def ensure_model(ctx: Ctx, index: pd.DataFrame, fold: int, samples_dir: Path) -> Path:
    d = ctx.pulled("model")
    path = d / f"fold{fold}.joblib"
    if path.exists():
        return path
    ctx.budget.check()
    train = index[index.fold != fold]
    parts = [np.load(samples_dir / f"{_stem(f)}.npz") for f in train.filename]
    X = np.concatenate([p["X"] for p in parts]).astype(np.float32)
    y = np.concatenate([p["y"] for p in parts])
    log.info("model     fold %d: fitting %s on %d pixels x %d features", fold,
             ctx.cfg.classifier.name, *X.shape)  # fmt: skip
    clf = make_classifier(ctx.cfg.classifier, ctx.cfg.run.seed, ctx.cfg.run.n_jobs).fit(X, y)
    dump_joblib(path, clf)
    ctx.stats["model"] += 1
    ctx.syncer.push(d)
    return path


def eval_fold(ctx: Ctx, val: pd.DataFrame, geo_dir: Path, fold: int) -> pd.DataFrame:
    rows = []
    for r in val.itertuples():
        g = read_json(geo_dir / f"{_stem(r.filename)}.json")
        pred = Ellipse.from_dict(g["ellipse"])
        m = image_metrics(pred, gt_ellipse(r.annot_path), ORIG_SHAPE, r.pixel_size_mm, r.hc_mm,
                          ctx.cfg.run.failure_mm)  # fmt: skip
        rows.append({"filename": r.filename, "group": r.group, "fold": fold, "trimester": r.trimester,
                     "pixel_size_mm": r.pixel_size_mm, **m,
                     **{k: g[k] for k in ("score", "support", "inlier_frac", "fallback", "runtime_s")},
                     **{f"pred_{k}": v for k, v in g["ellipse"].items()}})  # fmt: skip
    return pd.DataFrame(rows)


def run_cv(cfg) -> dict:
    ctx, splits = setup(cfg, job_type="cv")
    try:
        index = train_index(ctx, splits)
        all_folds = sorted(index.fold.unique())
        folds = list(cfg.run.folds) if cfg.run.folds is not None else all_folds
        needed = index if len(folds) > 1 else index[index.fold != folds[0]]
        samples_dir = ensure_samples(ctx, needed)
        prob_dir = ctx.pulled("probmap") / "oof"
        geo_dir = ctx.pulled("geometry") / "oof"
        eval_dir = ctx.pulled("eval")

        for f in folds:
            out_csv = eval_dir / f"fold{f}.csv"
            if out_csv.exists():
                continue
            model_path = ensure_model(ctx, index, f, samples_dir)
            val = index[index.fold == f]
            _run_units(ctx, prob_dir.parent, [
                (prob_dir / f"{_stem(r.filename)}.png", unit_probmap, (r._asdict(), cfg, [str(model_path)]))
                for r in val.itertuples()], "probmap")  # fmt: skip
            _run_units(ctx, geo_dir.parent, [
                (geo_dir / f"{_stem(r.filename)}.json", unit_geometry,
                 (r._asdict(), cfg, prob_dir / f"{_stem(r.filename)}.png"))
                for r in val.itertuples()], "geometry")  # fmt: skip
            df = eval_fold(ctx, val, geo_dir, f)
            write_json(eval_dir / f"fold{f}.json", summarize(df))
            with atomic_path(out_csv) as tmp:
                df.to_csv(tmp, index=False)
            ctx.stats["eval"] += 1
            if ctx.run is not None:
                ctx.run.log({"fold": f, **{f"fold/{k}": v for k, v in summarize(df).items()}})
            ctx.syncer.push(eval_dir)

        per_image = pd.concat(
            [pd.read_csv(eval_dir / f"fold{f}.csv") for f in folds], ignore_index=True
        )
        summary = summarize(per_image)
        per_image.to_csv(eval_dir / "per_image.csv", index=False)
        write_json(eval_dir / "summary.json", {"run_id": ctx.run_id, "name": cfg.run.name,
                                               "folds": folds, **summary})  # fmt: skip
        _log_final(ctx, per_image, summary)
        log.info("SUMMARY %s", json.dumps({k: round(v, 3) if isinstance(v, float) else v
                                           for k, v in summary.items()}))  # fmt: skip
        return summary
    except BudgetExceeded as exc:
        log.warning("%s -> state saved; run the same command again to continue", exc)
        raise SystemExit(EXIT_BUDGET) from exc
    finally:
        _finish(ctx)


def run_test(cfg) -> Path:
    """Average of all CV fold models on the hidden test set -> grand-challenge CSV."""
    ctx, splits = setup(cfg, job_type="test")
    try:
        index = train_index(ctx, splits)
        samples_dir = ensure_samples(ctx, index)
        models = [
            str(ensure_model(ctx, index, f, samples_dir)) for f in sorted(index.fold.unique())
        ]
        test = load_index(ctx.paths.raw, "test")
        prob_dir = ctx.pulled("probmap") / "test"
        geo_dir = ctx.pulled("geometry") / "test"
        _run_units(ctx, prob_dir.parent, [
            (prob_dir / f"{_stem(r.filename)}.png", unit_probmap, (r._asdict(), cfg, models))
            for r in test.itertuples()], "probmap")  # fmt: skip
        _run_units(ctx, geo_dir.parent, [
            (geo_dir / f"{_stem(r.filename)}.json", unit_geometry,
             (r._asdict(), cfg, prob_dir / f"{_stem(r.filename)}.png"))
            for r in test.itertuples()], "geometry")  # fmt: skip
        rows = [submission_row(r.filename, Ellipse.from_dict(read_json(geo_dir / f"{_stem(r.filename)}.json")["ellipse"]),
                               r.pixel_size_mm) for r in test.itertuples()]  # fmt: skip
        out = write_submission(rows, ctx.paths.submissions / f"{cfg.run.name}_{ctx.run_id}.csv")
        log.info("submission written: %s (%d rows)", out, len(rows))
        if ctx.run is not None:
            import wandb

            art = wandb.Artifact(f"submission-{ctx.run_id}", type="submission")
            art.add_file(str(out))
            ctx.run.log_artifact(art)
        return out
    except BudgetExceeded as exc:
        log.warning("%s -> state saved; run the same command again to continue", exc)
        raise SystemExit(EXIT_BUDGET) from exc
    finally:
        _finish(ctx)


def _log_final(ctx: Ctx, per_image: pd.DataFrame, summary: dict) -> None:
    if ctx.run is None:
        return
    import wandb

    from hc18.viz.overlays import overlay

    ctx.run.summary.update({**summary, "status": "done"})
    ctx.run.log({"per_image": wandb.Table(dataframe=per_image)})
    worst = per_image.nlargest(ctx.cfg.logger.log_worst_k, "adf_mm")
    raw = ctx.paths.raw / "training_set"
    imgs = []
    for r in worst.itertuples():
        pred = Ellipse(r.pred_cx, r.pred_cy, r.pred_a, r.pred_b, r.pred_theta)
        gt = gt_ellipse(raw / r.filename.replace(".png", "_Annotation.png"))
        caption = f"{r.filename} T{r.trimester} ADF={r.adf_mm:.1f}mm"
        imgs.append(wandb.Image(overlay(read_gray(raw / r.filename), pred, gt), caption=caption))
    ctx.run.log({"worst_cases": imgs})


def _finish(ctx: Ctx) -> None:
    stats = dict(ctx.stats)
    write_json(ctx.paths.state / "last_run_stats.json",
               {"run_id": ctx.run_id, "computed": stats, "total": sum(stats.values()),
                "elapsed_min": round(ctx.budget.elapsed_min(), 2)})  # fmt: skip
    ctx.syncer.push_all()
    if ctx.run is not None:
        ctx.run.finish()
