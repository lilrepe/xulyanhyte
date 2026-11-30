import numpy as np
import pandas as pd

from hc18.eval.aggregate import bootstrap_ci, summarize
from hc18.eval.metrics import dice, ellipse_mask, hausdorff, image_metrics
from hc18.geometry.ellipse_fit import Ellipse


def test_identical_ellipses_give_perfect_scores():
    e = Ellipse(400.0, 270.0, 150.0, 110.0, 0.4)
    m = image_metrics(e, e, (540, 800), mm_per_px=0.15, hc_gt_mm=0.0)
    assert m["dice"] == 1.0
    assert m["hd_mm"] < 1e-9


def test_shifted_ellipse_hausdorff_and_dice():
    e1 = Ellipse(400.0, 270.0, 100.0, 100.0, 0.0)
    e2 = Ellipse(405.0, 270.0, 100.0, 100.0, 0.0)
    assert abs(hausdorff(e1, e2) - 5.0) < 0.1
    d = dice(ellipse_mask(e1, (540, 800)), ellipse_mask(e2, (540, 800)))
    assert 0.9 < d < 1.0


def test_summarize_reports_per_trimester():
    df = pd.DataFrame(
        {
            "adf_mm": [1.0, 3.0, 2.0],
            "df_mm": [1.0, -3.0, 2.0],
            "dice": [0.97, 0.95, 0.96],
            "hd_mm": [1.0, 2.0, 1.5],
            "failure": [False, False, False],
            "trimester": [1, 2, 2],
        }
    )
    s = summarize(df)
    assert s["n"] == 3 and abs(s["adf_mean"] - 2.0) < 1e-12
    assert s["t2_n"] == 2 and abs(s["t2_adf_mean"] - 2.5) < 1e-12


def test_bootstrap_ci_contains_mean():
    rng = np.random.default_rng(0)
    vals = rng.normal(2.0, 1.0, 300)
    groups = np.repeat(np.arange(100), 3)
    lo, hi = bootstrap_ci(vals, groups, n_boot=500)
    assert lo < vals.mean() < hi
