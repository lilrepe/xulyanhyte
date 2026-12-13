"""Preprocessing (course chapters 2-3: denoising and enhancement), selected by name in YAML."""

from __future__ import annotations

import numpy as np

from hc18.utils.registry import Registry

PREPROCESS = Registry("preprocess")


def _clahe(img: np.ndarray, clip: float, tile: int) -> np.ndarray:
    import cv2

    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(img)


@PREPROCESS.register("none")
def none(img: np.ndarray, cfg) -> np.ndarray:
    return img


@PREPROCESS.register("clahe")
def clahe(img: np.ndarray, cfg) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation."""
    return _clahe(img, cfg.clahe_clip, cfg.clahe_tile)


@PREPROCESS.register("median_clahe")
def median_clahe(img: np.ndarray, cfg) -> np.ndarray:
    """Median filter (speckle reduction) then CLAHE."""
    import cv2

    return _clahe(cv2.medianBlur(img, cfg.median_ksize), cfg.clahe_clip, cfg.clahe_tile)


@PREPROCESS.register("bilateral_clahe")
def bilateral_clahe(img: np.ndarray, cfg) -> np.ndarray:
    """Edge-preserving bilateral filter then CLAHE."""
    import cv2

    den = cv2.bilateralFilter(
        img, cfg.bilateral_d, cfg.bilateral_sigma_color, cfg.bilateral_sigma_space
    )
    return _clahe(den, cfg.clahe_clip, cfg.clahe_tile)


def preprocess(img: np.ndarray, cfg) -> np.ndarray:
    return PREPROCESS.get(cfg.name)(img, cfg)
