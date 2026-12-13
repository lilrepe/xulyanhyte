"""Every report figure is produced here, from cached results only (never drawn by hand).

    bash scripts/make_figures.sh experiment=baseline

Writes reports/figures/<run name>/<figure id>.{png,pdf} and reports/tables/<run name>_*.csv.
Add a figure by writing a function decorated with ``@figure("id")``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from hc18.pipeline.keys import stage_names  # noqa: E402
from hc18.utils.paths import Paths  # noqa: E402
from hc18.utils.registry import Registry  # noqa: E402

log = logging.getLogger(__name__)
FIGURES = Registry("figure")
TRI_COLORS = {1: "#1b9e77", 2: "#d95f02", 3: "#7570b3"}


class MissingData(Exception):
    pass


def figure(fig_id: str):
    return FIGURES.register(fig_id)


@dataclass
class FigCtx:
    cfg: object
    paths: Paths
    keys: dict
    run_id: str
    splits: pd.DataFrame
    per_image: pd.DataFrame | None

    def need_results(self) -> pd.DataFrame:
        if self.per_image is None:
            raise MissingData(
                f"no CV results for run {self.run_id}: run scripts/run_experiment.sh first"
            )
        return self.per_image


# --------------------------------------------------------------------------------------
@figure("data_overview")
def data_overview(fc: FigCtx):
    from hc18.data.dataset import load_index

    idx = load_index(fc.paths.raw, "train").merge(fc.splits, on="filename")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for t, g in idx.groupby("trimester"):
        ax[0].hist(g.hc_mm, bins=30, alpha=0.7, color=TRI_COLORS[t], label=f"T{t} (n={len(g)})")
    ax[0].set(xlabel="reference HC (mm)", ylabel="images", title="HC distribution")
    ax[0].legend()
    ax[1].scatter(idx.hc_mm, idx.pixel_size_mm, s=6, c=idx.trimester.map(TRI_COLORS))
    ax[1].set(xlabel="reference HC (mm)", ylabel="pixel size (mm)", title="zoom vs head size")
    ct = idx.groupby(["fold", "trimester"]).size().unstack(fill_value=0)
    ct.plot.bar(stacked=True, ax=ax[2], color=[TRI_COLORS[t] for t in ct.columns], rot=0)
    ax[2].set(xlabel="fold", ylabel="images", title="grouped, stratified folds")
    return fig


@figure("hc_scatter")
def hc_scatter(fc: FigCtx):
    df = fc.need_results()
    fig, ax = plt.subplots(figsize=(5, 5))
    for t, g in df.groupby("trimester"):
        ax.scatter(g.hc_gt_mm, g.hc_pred_mm, s=8, color=TRI_COLORS[t], label=f"T{t}")
    lim = [0, max(df.hc_gt_mm.max(), df.hc_pred_mm.max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set(xlim=lim, ylim=lim, xlabel="reference HC (mm)", ylabel="predicted HC (mm)",
           title=f"OOF predictions, ADF = {df.adf_mm.mean():.2f} ± {df.adf_mm.std(ddof=0):.2f} mm")  # fmt: skip
    ax.legend()
    return fig


@figure("bland_altman")
def bland_altman(fc: FigCtx):
    df = fc.need_results()
    mean = (df.hc_pred_mm + df.hc_gt_mm) / 2
    md, sd = df.df_mm.mean(), df.df_mm.std(ddof=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(mean, df.df_mm, s=8, c=df.trimester.map(TRI_COLORS))
    for y, ls in ((md, "-"), (md + 1.96 * sd, "--"), (md - 1.96 * sd, "--")):
        ax.axhline(y, color="k", ls=ls, lw=1)
    ax.set(xlabel="mean of predicted and reference HC (mm)", ylabel="predicted - reference (mm)",
           title=f"Bland-Altman: bias {md:.2f} mm, LoA ±{1.96 * sd:.2f} mm")  # fmt: skip
    return fig


@figure("error_by_trimester")
def error_by_trimester(fc: FigCtx):
    df = fc.need_results()
    groups = [g.adf_mm.values for _, g in df.groupby("trimester")]
    labels = [f"T{t}\n(n={len(g)})" for t, g in df.groupby("trimester")]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot(groups, tick_labels=labels, showfliers=True)
    ax.axhline(2.8, color="r", ls="--", lw=1, label="baseline van den Heuvel 2018 (2.8 mm)")
    ax.set(ylabel="absolute HC difference (mm)", title="error per trimester")
    ax.legend()
    return fig


@figure("worst_cases")
def worst_cases(fc: FigCtx, k: int = 6):
    from hc18.data.annotations import gt_ellipse
    from hc18.data.dataset import read_gray
    from hc18.geometry.ellipse_fit import Ellipse
    from hc18.viz.overlays import overlay

    df = fc.need_results().nlargest(k, "adf_mm")
    raw = fc.paths.raw / "training_set"
    fig, axes = plt.subplots(2, (k + 1) // 2, figsize=(4 * ((k + 1) // 2), 6))
    for ax, r in zip(axes.ravel(), df.itertuples(), strict=False):
        pred = Ellipse(r.pred_cx, r.pred_cy, r.pred_a, r.pred_b, r.pred_theta)
        gt = gt_ellipse(raw / r.filename.replace(".png", "_Annotation.png"))
        ax.imshow(overlay(read_gray(raw / r.filename), pred, gt))
        ax.set_title(
            f"{r.filename} T{r.trimester}\nADF {r.adf_mm:.1f} mm, score {r.score:.2f}", fontsize=9
        )
        ax.axis("off")
    fig.suptitle("worst cases (green: expert, red: prediction)")
    return fig


@figure("pipeline_steps")
def pipeline_steps(fc: FigCtx):
    """Every stage on the image with the median error: explains the method visually."""
    from hc18.data.annotations import gt_ellipse
    from hc18.data.dataset import read_gray, to_working
    from hc18.geometry.ellipse_fit import Ellipse
    from hc18.preprocess import preprocess
    from hc18.utils.io import read_png
    from hc18.viz.overlays import overlay

    df = fc.need_results()
    r = df.iloc[(df.adf_mm - df.adf_mm.median()).abs().argsort().iloc[0]]
    raw = fc.paths.raw / "training_set"
    img = read_gray(raw / r.filename)
    work = preprocess(to_working(img, fc.cfg.data.scale), fc.cfg.preprocess)
    probmap_dir = fc.paths.state / stage_names(fc.keys, fc.run_id)["probmap"]
    prob_path = probmap_dir / "oof" / f"{Path(r.filename).stem}.png"
    if not prob_path.exists():
        raise MissingData(f"{prob_path} missing")
    prob = read_png(prob_path)
    pred = Ellipse(r.pred_cx, r.pred_cy, r.pred_a, r.pred_b, r.pred_theta)
    gt = gt_ellipse(raw / r.filename.replace(".png", "_Annotation.png"))
    panels = [(img, "1. original", "gray"), (work, f"2. {fc.cfg.preprocess.name}", "gray"),
              (prob, f"3. skull probability ({fc.cfg.classifier.name})", "magma"),
              (overlay(img, pred, gt), f"4. ellipse: ADF {r.adf_mm:.1f} mm", None)]  # fmt: skip
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
    for ax, (im, title, cmap) in zip(axes, panels, strict=True):
        ax.imshow(im, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    return fig


# --------------------------------------------------------------------------------------
def make_figures(cfg) -> None:
    from hc18.pipeline.runner import resolve_ids
    from hc18.tracking.artifact_sync import pull_artifact

    paths, splits, keys, rid = resolve_ids(cfg)
    names = stage_names(keys, rid)
    eval_dir = paths.state / names["eval"]
    if not (eval_dir / "per_image.csv").exists() and cfg.logger.enabled:
        for stage in ("eval", "probmap"):
            pull_artifact(
                cfg.logger.entity, cfg.logger.project, names[stage], paths.state / names[stage]
            )
    per_image = (
        pd.read_csv(eval_dir / "per_image.csv") if (eval_dir / "per_image.csv").exists() else None
    )
    fc = FigCtx(cfg, paths, keys, rid, splits, per_image)

    out_dir = paths.figures / cfg.run.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for fig_id in FIGURES.names():
        try:
            fig = FIGURES.get(fig_id)(fc)
        except (MissingData, FileNotFoundError) as exc:
            log.warning("skip %s: %s", fig_id, exc)
            continue
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"{fig_id}.{ext}", dpi=200)
        plt.close(fig)
        log.info("figure %s", out_dir / f"{fig_id}.png")

    if per_image is not None:
        from hc18.eval.aggregate import summarize

        paths.tables.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"run": cfg.run.name, "run_id": rid, **summarize(per_image)}]).to_csv(
            paths.tables / f"{cfg.run.name}_summary.csv", index=False
        )
        per_image.to_csv(paths.tables / f"{cfg.run.name}_per_image.csv", index=False)
        log.info("tables in %s", paths.tables)
