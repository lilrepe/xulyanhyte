"""Checks on the real HC18 files; skipped when data/raw is missing (e.g. in CI)."""

import os
from pathlib import Path

import pandas as pd
import pytest

from hc18.geometry.hc import ramanujan_perimeter

ROOT = Path(os.environ.get("HC18_ROOT", Path(__file__).resolve().parents[1]))
RAW = Path(os.environ.get("HC18_DATA_DIR", ROOT / "data")) / "raw"
SPLITS = ROOT / "configs/splits/folds_v1.csv"
needs_data = pytest.mark.skipif(not (RAW / "training_set").exists(), reason="HC18 not downloaded")


@pytest.mark.data
@needs_data
def test_gt_ellipse_reproduces_reference_hc():
    from hc18.data.annotations import gt_ellipse
    from hc18.data.dataset import load_index

    idx = load_index(RAW, "train").sample(60, random_state=0)
    for r in idx.itertuples():
        e = gt_ellipse(r.annot_path)
        assert abs(ramanujan_perimeter(e.a, e.b) * r.pixel_size_mm - r.hc_mm) < 0.5, r.filename


@pytest.mark.skipif(not SPLITS.exists(), reason="split file not generated yet")
def test_committed_split_has_no_subject_leakage():
    from hc18.data.splits import check_splits

    df = pd.read_csv(SPLITS)
    check_splits(df)
    assert len(df) == 999 and df.fold.nunique() == 5


def test_split_groups_subjects_together():
    from hc18.data.splits import check_splits, make_splits

    pytest.importorskip("sklearn")
    names = [f"{i:03d}_HC.png" for i in range(40)] + [f"{i:03d}_2HC.png" for i in range(0, 40, 3)]
    index = pd.DataFrame(
        {"filename": names, "hc_mm": [60 + 7 * (i % 40) for i in range(len(names))]}
    )
    df = make_splits(index, n_folds=5, seed=0)
    check_splits(df)
