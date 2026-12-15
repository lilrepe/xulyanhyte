"""Cross-validation report of a DL run: per-image table, summary, figures (from code only).

Writes reports/tables/<run>_per_image.csv, reports/tables/<run>_summary.json and
reports/figures/<run>/<id>.png.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hc18.eval.aggregate import bootstrap_ci, summarize  # noqa: E402
from hc18.geometry.ellipse_fit import Ellipse, ellipse_points  # noqa: E402

log = logging.getLogger(__name__)
TRI_COLORS = {1: "#1b9e77", 2: "#d95f02", 3: "#7570b3"}  # same as hc18.viz.figures
BASELINE_MM = 2.8  # van den Heuvel et al. 2018, official test set


def collect(run_dir: Path, splits: pd.DataFrame) -> pd.DataFrame:
    parts = [pd.read_csv(p) for p in sorted(run_dir.glob("fold*/oof.csv"))]
    if not parts:
        raise FileNotFoundError(f"no fold*/oof.csv in {run_dir}: train first")
    df = pd.concat(parts, ignore_index=True)
    return df.merge(splits[["filename", "group", "trimester"]], on="filename", how="left")


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Area under the ROC curve of ``score`` for ``positive`` (Mann-Whitney, ties averaged)."""
    pos, neg = int(positive.sum()), int((~positive).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = pd.Series(score).rank().to_numpy()
    return float((ranks[positive].sum() - pos * (pos + 1) / 2) / (pos * neg))


def risk_coverage(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Keep the images with the lowest hc_std_mm first: (coverage, ADF of the kept images)."""
    adf = df.sort_values("hc_std_mm").adf_mm.to_numpy()
    k = np.arange(1, len(adf) + 1)
    return k / len(adf), np.cumsum(adf) / k


def uncertainty_summary(df: pd.DataFrame, bad_mm: float = 5.0) -> dict:
    """Is the uncertainty useful? Correlation with the error, AUROC for errors > bad_mm, and the
    ADF left when the most uncertain 10 / 20 % are sent to a sonographer."""
    if "hc_std_mm" not in df or df.hc_std_mm.isna().all():
        return {}
    d = df.dropna(subset=["hc_std_mm"])
    cov, risk = risk_coverage(d)
    at = {c: float(risk[max(0, int(np.ceil(c * len(d))) - 1)]) for c in (0.8, 0.9)}
    constant = d.hc_std_mm.nunique() < 2 or d.adf_mm.nunique() < 2
    rho = float("nan") if constant else float(d.hc_std_mm.corr(d.adf_mm, method="spearman"))
    return {"unc_spearman": rho,
            f"unc_auroc_gt{bad_mm:g}mm": auroc(d.hc_std_mm.to_numpy(), (d.adf_mm > bad_mm).to_numpy()),
            "adf_at_coverage_90": at[0.9], "adf_at_coverage_80": at[0.8],
            "unc_hc_std_median_mm": float(d.hc_std_mm.median())}  # fmt: skip


def summary_of(df: pd.DataFrame) -> dict:
    s = summarize(df)
    lo, hi = bootstrap_ci(df.adf_mm.to_numpy(), df.group.astype(str).to_numpy())
    s.update(adf_ci95_low=lo, adf_ci95_high=hi, folds=sorted(df.fold.unique().tolist()),
             review_rate=float(df.review.mean()),
             methods=df.method.value_counts().to_dict())  # fmt: skip
    s.update(uncertainty_summary(df))
    return s


def make_report(run_name: str, run_dir: Path, splits: pd.DataFrame, raw: Path,
                reports: Path) -> dict:  # fmt: skip
    df = collect(run_dir, splits)
    s = summary_of(df)
    tables, figs = reports / "tables", reports / "figures" / run_name
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / f"{run_name}_per_image.csv", index=False)
    (tables / f"{run_name}_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    histories = {
        int(p.parent.name[4:]): pd.read_csv(p) for p in sorted(run_dir.glob("fold*/history.csv"))
    }
    for name, fn in FIGURES.items():
        try:
            fig = fn(df, histories, raw)
        except FileNotFoundError as exc:
            log.warning("skip figure %s: %s", name, exc)
            continue
        fig.tight_layout()
        fig.savefig(figs / f"{name}.png", dpi=150)
        plt.close(fig)
    log.info("report: %s, %s", tables / f"{run_name}_summary.json", figs)
    return s


def format_summary(s: dict) -> str:
    lines = [
        f"Ảnh: {s['n']} (fold {s['folds']})",
        f"ADF  {s['adf_mean']:.2f} ± {s['adf_std']:.2f} mm  (CI95 {s['adf_ci95_low']:.2f}–"
        f"{s['adf_ci95_high']:.2f}; trung vị {s['adf_median']:.2f}; P95 {s['adf_p95']:.2f})",
        f"DF   {s['df_mean']:+.2f} ± {s['df_std']:.2f} mm   Dice {s['dice_mean']:.4f}   "
        f"HD {s['hd_mean']:.2f} mm",
        f"Lỗi > 10 mm: {100 * s['failure_rate']:.1f} %   Cần xem lại: {100 * s['review_rate']:.1f} %",
    ]
    for t in (1, 2, 3):
        if f"t{t}_n" in s:
            lines.append(f"  Tam cá nguyệt {t}: n={s[f't{t}_n']:<4} ADF {s[f't{t}_adf_mean']:.2f}"
                         f" ± {s[f't{t}_adf_std']:.2f} mm")  # fmt: skip
    if "unc_spearman" in s:
        lines.append(f"Độ bất định: Spearman với |sai số| {s['unc_spearman']:+.2f}, AUROC phát hiện "
                     f"lỗi > 5 mm {s['unc_auroc_gt5mm']:.2f}; giữ 90 % ảnh chắc nhất: ADF "
                     f"{s['adf_at_coverage_90']:.2f} mm, giữ 80 %: {s['adf_at_coverage_80']:.2f} mm")  # fmt: skip
    return "\n".join(lines)


# ----------------------------------------------------------------------------------- figures
def hc_scatter(df, _h, _r):
    fig, ax = plt.subplots(figsize=(5, 5))
    for t, g in df.groupby("trimester"):
        ax.scatter(g.hc_gt_mm, g.hc_pred_mm, s=8, color=TRI_COLORS[t], label=f"T{t} (n={len(g)})")
    lim = [0, max(df.hc_gt_mm.max(), df.hc_pred_mm.max()) * 1.05]
    ax.plot(lim, lim, color="0.4", lw=1, ls="--")
    ax.set(xlim=lim, ylim=lim, xlabel="HC tham chiếu (mm)", ylabel="HC dự đoán (mm)",
           title=f"Out-of-fold: ADF {df.adf_mm.mean():.2f} ± {df.adf_mm.std(ddof=0):.2f} mm")  # fmt: skip
    ax.legend(frameon=False)
    return fig


def bland_altman(df, _h, _r):
    mean = (df.hc_pred_mm + df.hc_gt_mm) / 2
    md, sd = df.df_mm.mean(), df.df_mm.std(ddof=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(mean, df.df_mm, s=8, c=df.trimester.map(TRI_COLORS))
    for y, ls in ((md, "-"), (md + 1.96 * sd, "--"), (md - 1.96 * sd, "--")):
        ax.axhline(y, color="0.3", ls=ls, lw=1)
    ax.set(xlabel="trung bình HC dự đoán và tham chiếu (mm)", ylabel="dự đoán − tham chiếu (mm)",
           title=f"Bland–Altman: lệch {md:+.2f} mm, LoA ±{1.96 * sd:.2f} mm")  # fmt: skip
    return fig


def error_by_trimester(df, _h, _r):
    groups = [g.adf_mm.to_numpy() for _, g in df.groupby("trimester")]
    labels = [f"T{t}\n(n={len(g)})" for t, g in df.groupby("trimester")]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot(groups, tick_labels=labels, showfliers=True)
    ax.axhline(BASELINE_MM, color="#c0392b", ls="--", lw=1,
               label=f"baseline van den Heuvel 2018 ({BASELINE_MM} mm, tập test)")  # fmt: skip
    ax.set(ylabel="sai số tuyệt đối HC (mm)", title="Sai số theo tam cá nguyệt")
    ax.legend(frameon=False, fontsize=8)
    return fig


def training_curves(_d, histories, _r):
    if not histories:
        raise FileNotFoundError("no history.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, h in sorted(histories.items()):
        ax[0].plot(h.epoch, h.loss, lw=1.5, label=f"fold {k}")
        if "val_dice" in h:
            v = h.dropna(subset=["val_dice"])
            ax[1].plot(v.epoch, v.val_dice, marker="o", ms=4, lw=1.5, label=f"fold {k}")
    ax[0].set(xlabel="epoch", ylabel="BCE + Dice loss", title="Loss huấn luyện")
    ax[1].set(xlabel="epoch", ylabel="Dice", title="Dice trên fold kiểm định (chỉ để theo dõi)")
    ax[0].legend(frameon=False)
    return fig


def worst_cases(df, _h, raw: Path, k: int = 6):
    from hc18.data.annotations import gt_ellipse_from_mask
    from hc18.dl.data import read_gray

    folder = raw / "training_set"
    worst = df.nlargest(k, "adf_mm")
    fig, axes = plt.subplots(2, (k + 1) // 2, figsize=(4.2 * ((k + 1) // 2), 6.2))
    for ax, r in zip(np.ravel(axes), worst.itertuples(), strict=False):
        img = read_gray(folder / r.filename)
        gt = gt_ellipse_from_mask(read_gray(folder / r.filename.replace(".png", "_Annotation.png")))
        pred = Ellipse(r.pred_cx, r.pred_cy, r.pred_a, r.pred_b, r.pred_theta)
        ax.imshow(img, cmap="gray")
        for e, color in ((gt, "#2ecc71"), (pred, "#e74c3c")):
            p = ellipse_points(e, 360)
            ax.plot(np.r_[p[:, 0], p[0, 0]], np.r_[p[:, 1], p[0, 1]], color=color, lw=1.5)
        ax.set_title(f"{r.filename} T{r.trimester} ({r.method})\nADF {r.adf_mm:.1f} mm", fontsize=9)
        ax.axis("off")
    fig.suptitle("Các ca sai nhiều nhất (xanh: chuyên gia, đỏ: mô hình)")
    return fig


def uncertainty(df, _h, _r):
    if "hc_std_mm" not in df or df.hc_std_mm.isna().all():
        raise FileNotFoundError("no hc_std_mm column (predict.uncertainty is off)")
    d = df.dropna(subset=["hc_std_mm"])
    cov, risk = risk_coverage(d)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(d.hc_std_mm, d.adf_mm, s=8, c=d.trimester.map(TRI_COLORS))
    if (d.hc_std_mm > 0).all():
        ax[0].set_xscale("log")
    ax[0].set(xlabel="độ lệch chuẩn HC giữa các thành viên (mm)",
              ylabel="sai số tuyệt đối HC (mm)",
              title=f"Spearman {uncertainty_summary(d)['unc_spearman']:+.2f}")  # fmt: skip
    ax[1].plot(cov * 100, risk, lw=2)
    ax[1].axhline(d.adf_mm.mean(), color="0.5", ls="--", lw=1, label="giữ tất cả")
    ax[1].set(xlabel="% ảnh mô hình tự đo (còn lại chuyển người đo)",
              ylabel="ADF của các ảnh mô hình tự đo (mm)", title="Risk–coverage")  # fmt: skip
    ax[1].invert_xaxis()
    ax[1].legend(frameon=False)
    return fig


FIGURES = {"hc_scatter": hc_scatter, "bland_altman": bland_altman,
           "error_by_trimester": error_by_trimester, "training_curves": training_curves,
           "worst_cases": worst_cases, "uncertainty": uncertainty}  # fmt: skip
