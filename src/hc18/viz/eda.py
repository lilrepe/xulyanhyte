"""EDA of HC18 for the report: measurements on every image, figures, and one JSON of numbers.

    bash scripts/make_eda.sh

Needs only numpy, scipy, pandas, matplotlib and pillow (no OpenCV, no trained model, no fold
file). Writes reports/figures/eda/*.png and reports/tables/eda{.json,_per_image.csv}, then
refreshes the figures embedded in docs/BAO_CAO_EDA_MO_HINH.html (``<img data-fig="id" ...>``).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_erosion, map_coordinates  # noqa: E402

from hc18.data.annotations import gt_ellipse_from_mask  # noqa: E402
from hc18.data.dataset import load_index  # noqa: E402
from hc18.data.splits import group_of  # noqa: E402
from hc18.eval.metrics import ellipse_mask  # noqa: E402
from hc18.geometry.ellipse_fit import Ellipse, ellipse_points, fit_direct  # noqa: E402
from hc18.geometry.hc import (  # noqa: E402
    hadlock_ga_weeks,
    ramanujan_perimeter,
    trimester_from_ga,
)

TRI_COLORS = {1: "#257de0", 2: "#f47230", 3: "#00b894"}  # colour-blind safe in all pairs
TRI_NAMES = {1: "Tam cá nguyệt 1", 2: "Tam cá nguyệt 2", 3: "Tam cá nguyệt 3"}
INK, MUTED, GRID = "#1f2933", "#5f6b7a", "#e3e7ec"
OFFSETS_MM = np.round(np.arange(-6, 6.01, 0.1), 2)  # along the outward normal, 0 = expert ellipse
INPUT_SIZES = {
    "128×128": (128, 128),
    "256×256": (256, 256),
    "512×346": (512, 346),
    "800×540 (gốc)": None,
}
VISIBLE_CONTRAST = 40  # grey levels between the skull echo and the tissue inside the head
CONTRASTS = (20, 40, 60)  # sensitivity check of that choice
ANGLE_BINS = np.arange(0, 91, 15)


def read(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def normals(e: Ellipse, n: int = 360) -> np.ndarray:
    """Outward unit normals at the points of ``ellipse_points(e, n)``."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    u, v = np.cos(t) / e.a, np.sin(t) / e.b
    s = np.hypot(u, v)
    ct, st = math.cos(e.theta), math.sin(e.theta)
    return np.column_stack([(u * ct - v * st) / s, (u * st + v * ct) / s])


def hc_from_boundary_pixels(mask: np.ndarray, sx: float, sy: float) -> float:
    """Usual recipe: fit an ellipse through the outermost pixels of the binary mask."""
    ys, xs = np.nonzero(mask & ~binary_erosion(mask, border_value=1))
    e = fit_direct(np.column_stack([(xs + 0.5) / sx - 0.5, (ys + 0.5) / sy - 0.5]))
    return ramanujan_perimeter(e.a, e.b)


def hc_from_moments(mask: np.ndarray) -> float:
    """Ellipse with the same second-order moments as the region (semi-axis = 2 * sqrt(eigenvalue))."""
    ys, xs = np.nonzero(mask)
    lo, hi = np.linalg.eigvalsh(np.cov(np.column_stack([xs, ys]).T))
    return ramanujan_perimeter(2 * math.sqrt(hi), 2 * math.sqrt(lo))


def measure_test_image(row: dict) -> dict:
    img = read(row["image_path"])
    return {"filename": row["filename"], "h": img.shape[0], "w": img.shape[1],
            "md5": hashlib.md5(img.tobytes()).hexdigest()}  # fmt: skip


def measure_train_image(row: dict) -> dict:
    img = read(row["image_path"])
    h, w = img.shape
    px = row["pixel_size_mm"]
    e = gt_ellipse_from_mask(read(row["annot_path"]))
    out = {**measure_test_image(row), **e.to_dict(), "ratio": e.b / e.a,
           "area_frac": math.pi * e.a * e.b / (h * w),
           "hc_fit_err": ramanujan_perimeter(e.a, e.b) * px - row["hc_mm"]}  # fmt: skip

    # Grey-level profile across the expert contour, in mm.
    p, n = ellipse_points(e), normals(e)
    out["outside_frac"] = float(((p < 0) | (p > (w - 1, h - 1))).any(axis=1).mean())
    d = OFFSETS_MM / px
    prof = map_coordinates(img.astype(float), [p[:, 1:] + n[:, 1:] * d, p[:, :1] + n[:, :1] * d],
                           order=1, cval=0.0)  # fmt: skip
    out["profile"] = prof.mean(axis=0)
    near = np.abs(OFFSETS_MM) <= 3
    out["peak_mm"] = float(OFFSETS_MM[near][out["profile"][near].argmax()])
    contrast = (prof[:, np.abs(OFFSETS_MM) <= 2].max(axis=1)
                - np.median(prof[:, OFFSETS_MM < -3], axis=1))  # fmt: skip
    out["visible"] = float((contrast > VISIBLE_CONTRAST).mean())
    tilt = np.degrees(np.arccos(np.clip(np.abs(n[:, 1]), 0, 1)))  # 0 = skull facing the probe axis
    k = np.clip(np.digitize(tilt, ANGLE_BINS) - 1, 0, len(ANGLE_BINS) - 2)
    for c in CONTRASTS:
        out[f"visible_by_angle_{c}"] = np.array([(contrast[k == i] > c).mean() if (k == i).any() else np.nan
                                                 for i in range(len(ANGLE_BINS) - 1)])  # fmt: skip

    # HC error of a *perfect* segmentation, caused only by input size and fitting recipe.
    full = ellipse_mask(e, (h, w))
    for name, size in INPUT_SIZES.items():
        tw, th = size or (w, h)
        # BILINEAR antialiases; BOX would give many exact 0.5 ties, so a result set by rounding.
        soft = Image.fromarray(full.astype(np.float32)).resize((tw, th), Image.Resampling.BILINEAR)
        hard = np.asarray(soft) > 0.5
        back = np.asarray(soft.resize((w, h), Image.Resampling.BILINEAR)) > 0.5
        out[f"edge|{name}"] = hc_from_boundary_pixels(hard, tw / w, th / h) * px - row["hc_mm"]
        out[f"moment|{name}"] = hc_from_moments(back) * px - row["hc_mm"]
    return out


# ---------------------------------------------------------------------------------- figures
def vn(x: float, fmt: str) -> str:
    """Format a number with a decimal comma."""
    return format(x, fmt).replace(".", ",")


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.yaxis.set_major_formatter(lambda y, _: vn(y, ".3g"))
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b8c2cf")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def outline(ax, e: Ellipse) -> None:
    p = ellipse_points(e)
    ax.plot(*np.vstack([p, p[:1]]).T, color="#ffd21f", lw=1.6)


def ellipse_of(r) -> Ellipse:
    return Ellipse(r.cx, r.cy, r.a, r.b, r.theta)


def fig_samples(df: pd.DataFrame):
    """Top: image closest to the median HC of each trimester; bottom: same with the expert ellipse."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.7))
    for col, (t, g) in enumerate(df.groupby("trimester")):
        r = g.loc[(g.hc_mm - g.hc_mm.median()).abs().idxmin()]
        for ax in axes[:, col]:
            ax.imshow(read(r.image_path), cmap="gray", vmin=0, vmax=255)
            ax.axis("off")
        outline(axes[1, col], ellipse_of(r))
        axes[0, col].set_title(f"{TRI_NAMES[t]}: HC {r.hc_mm:.0f} mm, {vn(r.pixel_size_mm, '.3f')} mm/pixel",
                               fontsize=10.5, color=INK)  # fmt: skip
    return fig


def fig_hard_cases(df: pd.DataFrame):
    """Per trimester, the two images whose skull echo is visible on the smallest part of the contour."""
    worst = (
        df.sort_values("visible").groupby("trimester").head(2).sort_values(["trimester", "visible"])
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.9))
    for ax, r in zip(axes.T.ravel(), worst.itertuples(), strict=True):
        ax.imshow(read(r.image_path), cmap="gray", vmin=0, vmax=255)
        outline(ax, ellipse_of(r))
        ax.set_title(
            f"{r.filename} (TCN {r.trimester}): thấy rõ {r.visible:.0%} đường viền",
            fontsize=9.5,
            color=INK,
        )
        ax.axis("off")
    return fig


def fig_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    bins = np.arange(40, 361, 10)
    groups = [g for _, g in df.groupby("trimester")]
    ax[0].hist([g.hc_mm for g in groups], bins=bins, stacked=True, color=list(TRI_COLORS.values()),
               edgecolor="white", lw=0.8, label=[f"{TRI_NAMES[t]} ({len(g)} ảnh)" for t, g in enumerate(groups, 1)])  # fmt: skip
    style(ax[0], "Phân bố chu vi đầu", "HC tham chiếu (mm)", "số ảnh")
    ax[0].legend(frameon=False, labelcolor=INK)
    for t, g in df.groupby("trimester"):
        ax[1].scatter(
            g.hc_mm,
            g.pixel_size_mm,
            s=16,
            color=TRI_COLORS[t],
            edgecolor="white",
            lw=0.4,
            label=TRI_NAMES[t],
        )
    style(
        ax[1], "Mức phóng to thay đổi theo từng ảnh", "HC tham chiếu (mm)", "kích thước pixel (mm)"
    )
    ax[1].legend(frameon=False, labelcolor=INK)
    return fig


def fig_skull_profile(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for t, g in df.groupby("trimester"):
        m = np.stack(g.profile).mean(axis=0)
        k = m.argmax()
        ax.plot(OFFSETS_MM, m, color=TRI_COLORS[t], lw=2,
                label=f"{TRI_NAMES[t]}: đỉnh ở {vn(OFFSETS_MM[k], '+.1f')} mm")  # fmt: skip
        ax.plot(OFFSETS_MM[k], m[k], "o", color=TRI_COLORS[t], ms=8, mec="white", mew=1.5)
    ax.axvline(0, color=INK, lw=1.2, ls="--")
    ax.set_ylim(0, None)
    ax.text(0.12, 4, "nhãn của chuyên gia", color=INK, fontsize=9.5)
    style(ax, "Độ sáng trung bình khi cắt ngang đường viền",
          "khoảng cách tới nhãn (mm): âm = phía trong đầu, dương = phía ngoài", "mức xám trung bình")  # fmt: skip
    ax.legend(frameon=False, labelcolor=INK)
    return fig


def fig_visibility(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 3.9))
    mid = (ANGLE_BINS[:-1] + ANGLE_BINS[1:]) / 2
    for t, g in df.groupby("trimester"):
        y = 100 * np.nanmean(np.stack(g[f"visible_by_angle_{VISIBLE_CONTRAST}"]), axis=0)
        ax.plot(
            mid, y, "-o", color=TRI_COLORS[t], lw=2, ms=8, mec="white", mew=1.5, label=TRI_NAMES[t]
        )
    ax.set(ylim=(0, 100), xlim=(0, 90))
    ax.set_xticks(ANGLE_BINS)
    style(ax, "Xương sọ thấy rõ hay không tùy hướng của nó trong ảnh",
          "góc giữa pháp tuyến đường viền và phương thẳng đứng (độ): 0 = trên/dưới, 90 = hai bên",
          "% đường viền thấy rõ")  # fmt: skip
    ax.legend(frameon=False, labelcolor=INK, loc="lower left")
    return fig


def fig_fit_floor(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 3.9))
    x = np.arange(len(INPUT_SIZES))
    for i, (kind, label, color) in enumerate([("edge", "fit qua pixel biên của mask", "#f47230"),
                                              ("moment", "phóng về cỡ gốc, fit theo moment", "#257de0")]):  # fmt: skip
        y = [df[f"{kind}|{s}"].abs().mean() for s in INPUT_SIZES]
        bars = ax.bar(x + (i - 0.5) * 0.34, y, 0.32, color=color, label=label)
        ax.bar_label(bars, [vn(v, ".2f") for v in y], padding=3, color=INK)
    ax.set_xticks(x, list(INPUT_SIZES))
    ax.set_ylim(0, 1.15 * max(df[f"edge|{s}"].abs().mean() for s in INPUT_SIZES))
    style(
        ax,
        "Sai số HC khi phân vùng hoàn hảo",
        "kích thước ảnh đưa vào mô hình",
        "sai số tuyệt đối trung bình (mm)",
    )
    ax.legend(frameon=False, labelcolor=INK)
    return fig


FIGS = {"samples": fig_samples, "distribution": fig_distribution, "skull_profile": fig_skull_profile,
        "visibility": fig_visibility, "hard_cases": fig_hard_cases, "fit_floor": fig_fit_floor}  # fmt: skip


# ---------------------------------------------------------------------------------- numbers
def near_duplicates(train: pd.DataFrame, test: pd.DataFrame, threshold: float = 0.95) -> dict:
    """Pairs of images whose 60x40 thumbnails are almost identical (Pearson correlation)."""
    both = pd.concat([train.assign(split="train"), test.assign(split="test")], ignore_index=True)
    x = np.stack([np.asarray(Image.open(p).convert("L").resize((60, 40), Image.Resampling.BOX), float).ravel()
                  for p in both.image_path])  # fmt: skip
    x -= x.mean(axis=1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    i, j = np.triu_indices(len(both), 1)
    corr = (x @ x.T)[i, j]
    split, group = both.split.to_numpy(), both.group.to_numpy()
    in_train = (split[i] == "train") & (split[j] == "train")
    same = in_train & (group[i] == group[j])
    name = both.split + "/" + both.filename
    hits = np.flatnonzero((corr > threshold) & ~same)
    return {"threshold": threshold, "pairs_same_code_train": int((same & (corr > threshold)).sum()),
            "pairs_other": [[name[i[k]], name[j[k]], round(float(corr[k]), 4)] for k in hits],
            "max_corr_between_codes_train": float(corr[in_train & ~same].max())}  # fmt: skip


def leak_of_random_split(group: np.ndarray, test_frac: float = 0.2, n_rep: int = 2000) -> float:
    """Expected share of held-out images that have an image of the same code in the training part
    when images, not codes, are split at random."""
    rng = np.random.default_rng(0)
    n_test, shares = round(test_frac * len(group)), []
    for _ in range(n_rep):
        order = rng.permutation(len(group))
        shares.append(np.isin(group[order[:n_test]], group[order[n_test:]]).mean())
    return float(np.mean(shares))


def summary(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    def odd(d):
        return int(((d.w != 800) | (d.h != 540)).sum())

    per_group = train.groupby("group").hc_mm.agg(["size", "min", "max"])
    spread = (per_group["max"] - per_group["min"])[per_group["size"] > 1]
    tri = {}
    for t, g in train.groupby("trimester"):
        m = np.stack(g.profile).mean(axis=0)
        tri[int(t)] = {
            "n": len(g), "hc_mean": g.hc_mm.mean(), "hc_min": g.hc_mm.min(), "hc_max": g.hc_mm.max(),
            "px_mean": g.pixel_size_mm.mean(), "area_frac_mean": g.area_frac.mean(),
            "ratio_mean": g.ratio.mean(), "visible_mean": g.visible.mean(),
            "profile_peak_mm": float(OFFSETS_MM[m.argmax()]),
            "peak_per_image_mm": dict(zip(("q25", "median", "q75"), g.peak_mm.quantile([0.25, 0.5, 0.75]), strict=True)),
            "peak_inside_share": (g.peak_mm < 0).mean(),
            "visible_top_vs_side": {c: np.nanmean(np.stack(g[f"visible_by_angle_{c}"]), axis=0)[[0, -1]].tolist()
                                    for c in CONTRASTS},
            "hc_change_per_px_shift_mm": float((2 * math.pi * g.pixel_size_mm).mean()),
        }  # fmt: skip
    fit = {c: {"bias": train[c].mean(), "mae": train[c].abs().mean(),
               "mae_by_trimester": train[c].abs().groupby(train.trimester).mean().to_dict()}
           for c in train if "|" in c}  # fmt: skip
    return {
        "n_train": len(train), "n_test": len(test), "n_groups_train": int(train.group.nunique()),
        "groups_with_several_images": int((per_group["size"] > 1).sum()),
        "hc_spread_within_group_mm": {"median": spread.median(), "mean": spread.mean(), "max": spread.max()},
        "not_800x540": {"train": odd(train), "test": odd(test)},
        "random_image_split_leak_share": leak_of_random_split(train.group.to_numpy()),
        "near_duplicates": near_duplicates(train, test),
        "identical_images_train": train[train.md5.duplicated(keep=False)].filename.tolist(),
        "pixel_size_mm": {"train": [train.pixel_size_mm.min(), train.pixel_size_mm.max()],
                          "test": [test.pixel_size_mm.min(), test.pixel_size_mm.max()]},
        "corr_pixel_size_hc": float(np.corrcoef(train.pixel_size_mm, train.hc_mm)[0, 1]),
        "ratio": {"min": train.ratio.min(), "mean": train.ratio.mean(), "max": train.ratio.max()},
        "head_leaves_image": int((train.outside_frac > 0).sum()),
        "ellipse_vs_csv_hc_mm": {"mean": train.hc_fit_err.abs().mean(), "max": train.hc_fit_err.abs().max()},
        "trimester": tri, "perfect_mask_error_mm": fit,
    }  # fmt: skip


def embed(report: Path, fig_dir: Path) -> None:
    """Refresh ``<img data-fig="id" src="...">`` so that the report stays a single file."""

    def repl(m: re.Match) -> str:
        data = base64.b64encode((fig_dir / f"{m[1]}.png").read_bytes()).decode()
        return f'<img data-fig="{m[1]}" src="data:image/png;base64,{data}"'

    html = report.read_text(encoding="utf-8")
    report.write_text(
        re.sub(r'<img data-fig="(\w+)" src="[^"]*"', repl, html), encoding="utf-8", newline="\n"
    )


def main() -> None:
    root = Path(os.environ.get("HC18_ROOT", "."))
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--raw-dir", type=Path, default=Path(os.environ.get("HC18_DATA_DIR", root / "data")) / "raw"
    )
    ap.add_argument("--report", type=Path, default=root / "docs/BAO_CAO_EDA_MO_HINH.html")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()

    train, test = load_index(args.raw_dir, "train"), load_index(args.raw_dir, "test")
    with ProcessPoolExecutor(args.jobs) as ex:
        m_train = list(ex.map(measure_train_image, train.to_dict("records"), chunksize=8))
        m_test = list(ex.map(measure_test_image, test.to_dict("records"), chunksize=8))
    train = train.merge(pd.DataFrame(m_train), on="filename", validate="1:1")
    test = test.merge(pd.DataFrame(m_test), on="filename", validate="1:1")
    train["group"], test["group"] = train.filename.map(group_of), test.filename.map(group_of)
    train["trimester"] = train.hc_mm.map(hadlock_ga_weeks).map(trimester_from_ga)

    fig_dir, tab_dir = root / "reports/figures/eda", root / "reports/tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGS.items():
        fig = draw(train)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{name}.png", dpi=130)
        plt.close(fig)
    train.drop(columns=["profile", "image_path", "annot_path", *(f"visible_by_angle_{c}" for c in CONTRASTS)]).to_csv(
        tab_dir / "eda_per_image.csv", index=False)  # fmt: skip
    text = json.dumps(summary(train, test), indent=1, ensure_ascii=False, default=float)
    (tab_dir / "eda.json").write_text(text, encoding="utf-8")
    print(text)
    if args.report.exists():
        embed(args.report, fig_dir)
        print(f"figures embedded in {args.report}")


if __name__ == "__main__":
    main()
