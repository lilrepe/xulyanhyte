"""Network-resolution copies of HC18 images and filled ground-truth masks, cached on disk.

An image of size h x w is resized keeping its aspect ratio so that it fits the network
input (out_h x out_w), then padded with zeros at the bottom and right ("letterbox").
800x540 becomes 512x346 plus 6 padding rows for a 512x352 input. Predictions go back by
cropping the padding and resizing to h x w, so the ellipse is fitted at original resolution.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from hc18.data.annotations import gt_ellipse_from_mask
from hc18.data.dataset import load_index
from hc18.eval.metrics import ellipse_mask

log = logging.getLogger(__name__)
CACHE_VERSION = 1  # bump when the cached arrays change meaning


@dataclass(frozen=True)
class Letterbox:
    h: int  # original image size
    w: int
    nh: int  # size of the resized image inside the network input
    nw: int
    out_h: int  # network input size
    out_w: int


def letterbox(h: int, w: int, out_h: int, out_w: int) -> Letterbox:
    s = min(out_w / w, out_h / h)
    return Letterbox(h, w, min(out_h, round(h * s)), min(out_w, round(w * s)), out_h, out_w)


def read_gray(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"))


def to_network(x: np.ndarray, lb: Letterbox) -> np.ndarray:
    """float32 array in [0, 1] (image) or mask, resized with anti-aliasing and padded."""
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None, None]
    t = F.interpolate(t, size=(lb.nh, lb.nw), mode="bilinear", align_corners=False, antialias=True)
    out = np.zeros((lb.out_h, lb.out_w), np.float32)
    out[: lb.nh, : lb.nw] = t[0, 0].numpy()
    return out


def to_original(prob: torch.Tensor, lb: Letterbox) -> torch.Tensor:
    """(out_h, out_w) network-resolution map -> (h, w) map at the original resolution."""
    t = prob[: lb.nh, : lb.nw][None, None].float()
    return F.interpolate(t, size=(lb.h, lb.w), mode="bilinear", align_corners=False)[0, 0]


@dataclass
class Cached:
    """One split at network resolution. images/masks: uint8 (N, out_h, out_w)."""

    filenames: np.ndarray
    shapes: np.ndarray  # (N, 2) original h, w
    pixel_size: np.ndarray
    images: np.ndarray
    hc_mm: np.ndarray | None = None
    masks: np.ndarray | None = None  # filled reference ellipse, 0..255 (soft at the border)
    gt: np.ndarray | None = None  # (N, 5) reference ellipse cx, cy, a, b, theta in original px

    def letterbox(self, i: int) -> Letterbox:
        h, w = (int(v) for v in self.shapes[i])
        return letterbox(h, w, self.images.shape[1], self.images.shape[2])

    def mm_per_network_px(self) -> np.ndarray:
        """(N,) mm per pixel of the network input: pixel size times the letterbox shrink."""
        out = np.empty(len(self.filenames), np.float32)
        for i in range(len(out)):
            lb = self.letterbox(i)
            out[i] = float(self.pixel_size[i]) * lb.h / lb.nh
        return out


def load_cached(raw_dir: Path, cache_dir: Path, split: str, out_h: int, out_w: int,
                limit: int | None = None) -> Cached:  # fmt: skip
    """Build (once) and load the network-resolution arrays of ``split`` (train | test)."""
    path = cache_dir / "dl" / f"{split}_{out_w}x{out_h}_v{CACHE_VERSION}.npz"
    if not path.exists():
        _build(raw_dir, split, out_h, out_w, path)
    z = np.load(path, allow_pickle=False)
    n = len(z["filenames"]) if limit is None else min(limit, len(z["filenames"]))
    get = {k: z[k][:n] for k in z.files}
    return Cached(
        filenames=get["filenames"], shapes=get["shapes"], pixel_size=get["pixel_size"],
        images=get["images"], hc_mm=get.get("hc_mm"), masks=get.get("masks"), gt=get.get("gt"),
    )  # fmt: skip


def _build(raw_dir: Path, split: str, out_h: int, out_w: int, path: Path) -> None:
    idx = load_index(raw_dir, split)
    log.info("caching %d %s images at %dx%d -> %s", len(idx), split, out_w, out_h, path)
    arrays: dict[str, list] = {"filenames": [], "shapes": [], "pixel_size": [], "images": []}
    if split == "train":
        arrays.update(hc_mm=[], masks=[], gt=[])
    for r in idx.itertuples():
        img = read_gray(r.image_path)
        lb = letterbox(*img.shape, out_h, out_w)
        arrays["filenames"].append(r.filename)
        arrays["shapes"].append(img.shape)
        arrays["pixel_size"].append(r.pixel_size_mm)
        arrays["images"].append(np.round(to_network(img, lb)).astype(np.uint8))
        if split == "train":
            e = gt_ellipse_from_mask(read_gray(r.annot_path))
            filled = ellipse_mask(e, img.shape).astype(np.float32) * 255
            arrays["masks"].append(np.round(to_network(filled, lb)).astype(np.uint8))
            arrays["gt"].append([e.cx, e.cy, e.a, e.b, e.theta])
            arrays["hc_mm"].append(r.hc_mm)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **{k: np.asarray(v) for k, v in arrays.items()})
    tmp.replace(path)
