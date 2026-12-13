"""Pictures for docs/MO_HINH_DE_XUAT.html: what each step of the proposed model does to one image.

    bash scripts/make_model_page.sh

The network is not trained yet, so its probability map is SIMULATED by blurring the expert mask;
the pictures say so. Everything after the map (region, moment fit, checks, RANSAC) is computed.
Writes reports/figures/model/*.png and refreshes the figures embedded in the page.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_fill_holes, gaussian_filter, label  # noqa: E402

from hc18.data.annotations import gt_ellipse_from_mask  # noqa: E402
from hc18.data.dataset import load_index  # noqa: E402
from hc18.eval.metrics import ellipse_mask  # noqa: E402
from hc18.geometry.ellipse_fit import Ellipse, ellipse_points, fit_ransac  # noqa: E402
from hc18.geometry.hc import ramanujan_perimeter  # noqa: E402
from hc18.viz.eda import INK, embed, read, vn  # noqa: E402

NET_W, NET_H = 512, 352  # network input; the resized image is padded at the bottom/right
BLUE, ORANGE, YELLOW = "#257de0", "#f47230", "#ffd21f"


def to_network(img: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Step 1: resize with the aspect ratio kept, then pad. Returns the input and (w, h) before padding."""
    h, w = img.shape
    s = min(NET_W / w, NET_H / h)
    tw, th = round(w * s), round(h * s)
    out = np.zeros((NET_H, NET_W), np.float32)
    out[:th, :tw] = np.asarray(
        Image.fromarray(img.astype(np.float32)).resize((tw, th), Image.Resampling.BILINEAR)
    )
    return out, (tw, th)


def to_original(prob: np.ndarray, inner: tuple[int, int], shape: tuple[int, int]) -> np.ndarray:
    """Step 3a: remove the padding and resize the probability map to the original size."""
    crop = Image.fromarray(prob[: inner[1], : inner[0]])
    return np.asarray(crop.resize((shape[1], shape[0]), Image.Resampling.BILINEAR))


def largest_region(prob: np.ndarray) -> np.ndarray:
    """Step 3b: threshold at 0.5, keep the largest connected region, fill its holes."""
    lab, _ = label(prob > 0.5)
    return binary_fill_holes(lab == np.bincount(lab.ravel())[1:].argmax() + 1)


def fit_moments(region: np.ndarray) -> Ellipse:
    """Step 3c: ellipse with the same centre and second-order moments as the region."""
    ys, xs = np.nonzero(region)
    val, vec = np.linalg.eigh(np.cov(np.stack([xs, ys])))
    return Ellipse(xs.mean(), ys.mean(), 2 * math.sqrt(val[1]), 2 * math.sqrt(val[0]),
                   math.atan2(vec[1, 1], vec[0, 1]) % math.pi)  # fmt: skip


def level_line(prob: np.ndarray) -> np.ndarray:
    """Sub-pixel points of the longest 0.5 level line of the map, (n, 2) as (x, y)."""
    fig, ax = plt.subplots()
    segs = ax.contour(prob, levels=[0.5]).allsegs[0]
    plt.close(fig)
    return max(segs, key=len)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def hc(e: Ellipse, px: float) -> float:
    return ramanujan_perimeter(e.a, e.b) * px


def canvas(shape: tuple[int, int], width: float = 4.2):
    """A figure that holds exactly one image, without margins."""
    fig = plt.figure(figsize=(width, width * shape[0] / shape[1]))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    return fig, ax


def caption(ax, text: str) -> None:
    ax.text(
        0.03,
        0.95,
        text,
        transform=ax.transAxes,
        va="top",
        color="white",
        fontsize=15,
        fontweight="bold",
    )


def draw(ax, e: Ellipse, color: str, **kw) -> None:
    p = ellipse_points(e)
    ax.plot(*np.vstack([p, p[:1]]).T, color=color, **{"lw": 2.2, **kw})


def tint(ax, region: np.ndarray, color: str = BLUE, alpha: float = 0.38) -> None:
    ax.imshow(
        np.dstack(
            [np.full(region.shape, c) for c in matplotlib.colors.to_rgb(color)] + [region * alpha]
        )
    )


def main() -> None:
    root = Path(os.environ.get("HC18_ROOT", "."))
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--raw-dir", type=Path, default=Path(os.environ.get("HC18_DATA_DIR", root / "data")) / "raw"
    )
    ap.add_argument("--page", type=Path, default=root / "docs/MO_HINH_DE_XUAT.html")
    ap.add_argument("--image", default="275_HC.png", help="training image to show")
    args = ap.parse_args()

    row = load_index(args.raw_dir, "train").set_index("filename").loc[args.image]
    img, px = read(row.image_path), row.pixel_size_mm
    truth = ellipse_mask(gt_ellipse_from_mask(read(row.annot_path)), img.shape)
    net_in, inner = to_network(img)
    prob_net = gaussian_filter(to_network(truth)[0], 2.5)  # stands in for the network output
    prob = to_original(prob_net, inner, img.shape)
    region = largest_region(prob)
    e = fit_moments(region)

    out = root / "reports/figures/model"
    out.mkdir(parents=True, exist_ok=True)

    def save(fig, name: str) -> None:
        fig.savefig(out / f"{name}.png", dpi=110)
        plt.close(fig)

    for name, data, cmap, vmax in [("step_original", img, "gray", 255), ("step_input", net_in, "gray", 255),
                                   ("step_prob", prob_net, "magma", 1)]:  # fmt: skip
        fig, ax = canvas(data.shape)
        ax.imshow(data, cmap=cmap, vmin=0, vmax=vmax)
        if name == "step_prob":
            caption(ax, "MÔ PHỎNG")
        save(fig, name)

    fig, ax = canvas(img.shape)
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    tint(ax, region)
    draw(ax, e, YELLOW)
    ct, st = math.cos(e.theta), math.sin(e.theta)
    for r, dx, dy in ((e.a, ct, st), (e.b, -st, ct)):
        ax.plot([e.cx, e.cx + r * dx], [e.cy, e.cy + r * dy], color="white", lw=1.8)
    ax.plot(e.cx, e.cy, "o", color="white", ms=5)
    for text, r, dx, dy in (("a", e.a, ct, st), ("b", e.b, -st, ct)):
        ax.annotate(text, (e.cx + r * dx / 2, e.cy + r * dy / 2), (7, 7), textcoords="offset points",
                    color="white", fontsize=15, fontweight="bold")  # fmt: skip
    save(fig, "step_fit")

    fig, ax = canvas(img.shape)
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    draw(ax, e, YELLOW)
    caption(ax, f"HC = {vn(hc(e, px), '.1f')} mm (mô phỏng)")
    save(fig, "step_result")

    # Step 4 on a simulated failure: the region leaks out of the head.
    yy, xx = np.mgrid[:NET_H, :NET_W]
    edge = ellipse_points(gt_ellipse_from_mask(read(row.annot_path)))[200] * inner[0] / img.shape[1]
    blob = ((xx - edge[0]) / 62) ** 2 + ((yy - edge[1]) / 40) ** 2 < 1
    blob[inner[1] :] = False
    bad = to_original(
        gaussian_filter(np.maximum(to_network(truth)[0], blob), 2.5), inner, img.shape
    )
    bad_region = largest_region(bad)
    e_bad = fit_moments(bad_region)
    pts = level_line(bad)
    pts = pts[
        (pts > 1).all(axis=1) & (pts < np.array(img.shape[::-1]) - 2).all(axis=1)
    ]  # not the image border
    e_fix, inliers = fit_ransac(pts)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.95))
    for ax, title in zip(axes, (
        f"Vùng bị rò (mô phỏng), khớp theo moment: HC {vn(hc(e_bad, px), '.1f')} mm",
        f"Khớp lại bằng RANSAC: HC {vn(hc(e_fix, px), '.1f')} mm, dùng {inliers.mean():.0%} điểm viền",
    ), strict=True):  # fmt: skip
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.axis("off")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    tint(axes[0], bad_region)
    draw(axes[0], e_bad, ORANGE)
    axes[1].scatter(*pts[~inliers].T, s=5, color=ORANGE)
    axes[1].scatter(*pts[inliers].T, s=5, color="#7cc0ff")
    draw(axes[1], e_fix, YELLOW, lw=1.4)
    fig.tight_layout()
    save(fig, "check_demo")

    print(
        f"{args.image}: reference {row.hc_mm:.2f} mm, {px:.4f} mm/px, resized {inner}, a={e.a:.2f} b={e.b:.2f} px"
    )
    print(
        f"clean: HC {hc(e, px):.2f} mm, ratio {e.b / e.a:.3f}, dice {dice(region, ellipse_mask(e, img.shape)):.4f}"
    )
    print(f"leak:  moments {hc(e_bad, px):.2f} mm (ratio {e_bad.b / e_bad.a:.3f}, "
          f"dice {dice(bad_region, ellipse_mask(e_bad, img.shape)):.4f}), RANSAC {hc(e_fix, px):.2f} mm")  # fmt: skip
    if args.page.exists():
        embed(args.page, out)
        print(f"figures embedded in {args.page}")


if __name__ == "__main__":
    main()
