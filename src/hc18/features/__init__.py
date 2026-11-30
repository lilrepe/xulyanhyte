"""Hand-crafted per-pixel features (course chapters 4 and 6), grouped and selected in YAML.

Each group returns a list of (name, HxW float32 map). All are classical filters, so every
feature has a direct visual/physical interpretation.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from hc18.utils.registry import Registry

FEATURES = Registry("feature group")


@FEATURES.register("intensity")
def intensity(img, mm_per_px, cfg):
    """Gaussian-smoothed brightness: the skull is the brightest structure."""
    return [("int_raw", img)] + [(f"int_s{s}", ndi.gaussian_filter(img, s)) for s in cfg.sigmas]


@FEATURES.register("gradient")
def gradient(img, mm_per_px, cfg):
    """Gradient magnitude: strength of the skull edges."""
    return [(f"grad_s{s}", ndi.gaussian_gradient_magnitude(img, s) * s) for s in cfg.sigmas]


@FEATURES.register("hessian")
def hessian(img, mm_per_px, cfg):
    """Hessian eigenvalues (scale-normalised). A bright ridge (skull band) has one strongly
    negative eigenvalue across the band and a small one along it."""
    out = []
    for s in cfg.sigmas:
        hxx = ndi.gaussian_filter(img, s, order=(0, 2))
        hyy = ndi.gaussian_filter(img, s, order=(2, 0))
        hxy = ndi.gaussian_filter(img, s, order=(1, 1))
        tmp = np.sqrt((hxx - hyy) ** 2 + 4 * hxy**2)
        l1 = 0.5 * (hxx + hyy + tmp) * s**2  # larger eigenvalue
        l2 = 0.5 * (hxx + hyy - tmp) * s**2  # smaller eigenvalue (most negative on ridges)
        out += [(f"hess_l1_s{s}", l1), (f"hess_l2_s{s}", l2), (f"ridge_s{s}", np.maximum(-l2, 0))]
    return out


@FEATURES.register("local_stats")
def local_stats(img, mm_per_px, cfg):
    """Local mean and standard deviation (texture / speckle level)."""
    out = []
    for w in cfg.local_windows:
        m = ndi.uniform_filter(img, w)
        sq = ndi.uniform_filter(img * img, w)
        out += [(f"mean_w{w}", m), (f"std_w{w}", np.sqrt(np.maximum(sq - m * m, 0)))]
    return out


@FEATURES.register("position")
def position(img, mm_per_px, cfg):
    """Normalised depth (y: distance from the probe) and distance from the image centre."""
    h, w = img.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot((xs - w / 2) / w, (ys - h / 2) / h)
    return [("pos_y", ys / h), ("pos_r", r)]


@FEATURES.register("pixel_size")
def pixel_size(img, mm_per_px, cfg):
    """Physical pixel size: lets one classifier adapt to all zoom levels/trimesters."""
    return [("mm_per_px", np.full(img.shape, mm_per_px, np.float32))]


def compute_features(img_u8: np.ndarray, mm_per_px: float, cfg) -> tuple[np.ndarray, list[str]]:
    """Return (H, W, C) float32 feature stack and the feature names."""
    img = img_u8.astype(np.float32) / 255.0
    names, maps = [], []
    for g in cfg.groups:
        for name, fmap in FEATURES.get(g)(img, mm_per_px, cfg):
            names.append(name)
            maps.append(fmap.astype(np.float32))
    return np.stack(maps, axis=-1), names
