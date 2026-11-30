"""Aggregate per-image results into the numbers reported in the paper/report."""

from __future__ import annotations

import numpy as np
import pandas as pd


def summarize(df: pd.DataFrame, prefix: str = "") -> dict:
    """Mean/std/median/P95 of ADF, signed DF, Dice, HD, failure rate; also per trimester."""
    if df.empty:
        return {f"{prefix}n": 0}
    out = {
        f"{prefix}n": len(df),
        f"{prefix}adf_mean": df.adf_mm.mean(),
        f"{prefix}adf_std": df.adf_mm.std(ddof=0),
        f"{prefix}adf_median": df.adf_mm.median(),
        f"{prefix}adf_p95": np.percentile(df.adf_mm, 95),
        f"{prefix}df_mean": df.df_mm.mean(),
        f"{prefix}df_std": df.df_mm.std(ddof=0),
        f"{prefix}dice_mean": df.dice.mean(),
        f"{prefix}hd_mean": df.hd_mm.mean(),
        f"{prefix}failure_rate": df.failure.mean(),
    }
    if "runtime_s" in df:
        out[f"{prefix}runtime_s_mean"] = df.runtime_s.mean()
    if "trimester" in df:
        for t, g in df.groupby("trimester"):
            out[f"{prefix}t{t}_n"] = len(g)
            out[f"{prefix}t{t}_adf_mean"] = g.adf_mm.mean()
            out[f"{prefix}t{t}_adf_std"] = g.adf_mm.std(ddof=0)
    return {k: (float(v) if isinstance(v, np.floating | float) else v) for k, v in out.items()}


def bootstrap_ci(
    values: np.ndarray, groups: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Group bootstrap CI of the mean (resample subjects, not images)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    means = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        means[i] = values[np.concatenate([idx_by_group[g] for g in pick])].mean()
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
