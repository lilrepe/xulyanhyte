"""Subject-grouped, trimester-stratified K-fold split of the HC18 training set.

Images of the same subject share the numeric prefix of the filename (``010_HC.png``,
``010_2HC.png``) and must stay in the same fold, otherwise validation scores leak.
The split file is committed (configs/splits/folds_v1.csv) so every machine uses the same folds.

Usage: python -m hc18.data.splits [--folds 5] [--seed 42] [--out configs/splits/folds_v1.csv]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from hc18.geometry.hc import hadlock_ga_weeks, trimester_from_ga


def group_of(filename: str) -> str:
    return filename.split("_")[0]


def make_splits(index: pd.DataFrame, n_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    from sklearn.model_selection import StratifiedGroupKFold

    df = index[["filename", "hc_mm"]].copy()
    df["group"] = df.filename.map(group_of)
    df["ga_weeks"] = df.hc_mm.map(hadlock_ga_weeks)
    df["trimester"] = df.ga_weeks.map(trimester_from_ga)
    df["fold"] = -1
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, val) in enumerate(skf.split(df, df.trimester, df.group)):
        df.loc[df.index[val], "fold"] = k
    assert (df.fold >= 0).all()
    return df[["filename", "group", "fold", "trimester", "ga_weeks"]].round({"ga_weeks": 2})


def check_splits(df: pd.DataFrame) -> None:
    """Every subject appears in exactly one fold."""
    folds_per_group = df.groupby("group").fold.nunique()
    leaking = folds_per_group[folds_per_group > 1]
    if len(leaking):
        raise AssertionError(f"subjects split across folds: {list(leaking.index)[:10]}")


def main() -> None:
    from hc18.data.dataset import load_index

    root = Path(os.environ.get("HC18_ROOT", "."))
    data_dir = Path(os.environ.get("HC18_DATA_DIR", root / "data"))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, default=data_dir / "raw")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=root / "configs/splits/folds_v1.csv")
    args = ap.parse_args()
    df = make_splits(load_index(args.raw_dir, "train"), args.folds, args.seed)
    check_splits(df)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby(["fold", "trimester"]).size().unstack(fill_value=0))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
