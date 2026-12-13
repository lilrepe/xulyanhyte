"""HC18 grand-challenge submission CSV.

Format (checked against the challenge page on 2026-12-09, including its 388_HC.png example):
filename, center_x_mm, center_y_mm, semi_axes_a_mm, semi_axes_b_mm, angle_rad
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from hc18.geometry.ellipse_fit import Ellipse

COLUMNS = [
    "filename",
    "center_x_mm",
    "center_y_mm",
    "semi_axes_a_mm",
    "semi_axes_b_mm",
    "angle_rad",
]


def submission_row(filename: str, e: Ellipse, pixel_size_mm: float) -> dict:
    """``e`` is in original-resolution pixels."""
    return {
        "filename": filename,
        "center_x_mm": e.cx * pixel_size_mm,
        "center_y_mm": e.cy * pixel_size_mm,
        "semi_axes_a_mm": e.a * pixel_size_mm,
        "semi_axes_b_mm": e.b * pixel_size_mm,
        "angle_rad": e.theta,
    }


def write_submission(rows: list[dict], path: Path) -> Path:
    df = pd.DataFrame(rows, columns=COLUMNS).sort_values("filename")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f")
    return path
