import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("yaml")

from hc18.dl.config import apply_overrides  # noqa: E402
from hc18.dl.data import letterbox, to_network, to_original  # noqa: E402
from hc18.dl.measure import fit_moments, hc_mm, measure  # noqa: E402
from hc18.eval.metrics import ellipse_mask  # noqa: E402
from hc18.geometry.ellipse_fit import Ellipse  # noqa: E402
from hc18.geometry.hc import ramanujan_perimeter  # noqa: E402

MEASURE = type("M", (), dict(ratio_min=0.6, hc_range_mm=[40, 380], region_dice_min=0.98,
                             ransac_threshold_px=2.0, fallback_hc_mm=180.0))  # fmt: skip
GT = Ellipse(410.3, 262.8, 256.7, 188.8, 0.35)  # about the size of image 275_HC


def test_letterbox_of_standard_image():
    lb = letterbox(540, 800, 352, 512)
    assert (lb.nh, lb.nw) == (346, 512)


def test_moments_recover_filled_ellipse():
    e = fit_moments(ellipse_mask(GT, (540, 800)))
    assert abs(e.cx - GT.cx) < 0.05 and abs(e.cy - GT.cy) < 0.05
    rel = ramanujan_perimeter(e.a, e.b) / ramanujan_perimeter(GT.a, GT.b) - 1
    assert abs(rel) < 1e-3 and abs(e.theta - GT.theta) < 1e-3


def test_network_round_trip_costs_little_hc():
    """Mask -> 512x352 -> back to 540x800 -> moments: the HC error of the resize alone."""
    lb = letterbox(540, 800, 352, 512)
    small = to_network(ellipse_mask(GT, (540, 800)).astype(np.float32), lb)
    back = to_original(torch.from_numpy(small), lb).numpy()
    m = measure(back, 0.12, MEASURE)
    assert m.method == "moments"
    assert abs(hc_mm(m.ellipse, 0.12) - hc_mm(GT, 0.12)) < 0.15


def test_leak_is_caught_and_refit_with_ransac():
    prob = ellipse_mask(GT, (540, 800)).astype(np.float32)
    prob[200:330, 600:720] = 1.0  # a bright structure glued to the head: +8 mm, Dice 0.955
    m = measure(prob, 0.12, MEASURE)
    assert m.method == "ransac" and "region_dice" in m.failed_checks
    assert abs(hc_mm(m.ellipse, 0.12) - hc_mm(GT, 0.12)) < 1.0


def test_empty_prediction_falls_back_to_a_circle():
    m = measure(np.zeros((540, 800), np.float32), 0.1, MEASURE)
    assert m.method == "fallback" and m.review
    assert math.isclose(hc_mm(m.ellipse, 0.1), 180.0, rel_tol=1e-6)


def test_unet_shape_and_size():
    from hc18.dl.model import UNetResNet

    net = UNetResNet(pretrained=False).eval()
    assert sum(p.numel() for p in net.parameters()) == 24_436_369
    with torch.no_grad():
        assert net(torch.rand(1, 1, 64, 96)).shape == (1, 1, 64, 96)


def test_augment_keeps_shapes_and_range():
    from hc18.dl.augment import augment

    cfg = type("A", (), dict(hflip=0.5, rotate_deg=20, scale=[0.85, 1.15], translate=0.08,
                             brightness=0.15, contrast=[0.8, 1.2], gamma=[0.7, 1.4], noise_std=0.02))  # fmt: skip
    x, y = torch.rand(4, 1, 64, 96), (torch.rand(4, 1, 64, 96) > 0.5).float()
    xa, ya = augment(x, y, cfg, torch.Generator().manual_seed(0))
    assert xa.shape == x.shape and ya.shape == y.shape
    assert (
        0 <= float(xa.min())
        and float(xa.max()) <= 1
        and 0 <= float(ya.min()) <= float(ya.max()) <= 1
    )


def test_overrides_parse_values_and_reject_unknown_keys():
    cfg = {"train": {"epochs": 60, "scale": [1, 2]}}
    out = apply_overrides(cfg, ["train.epochs=5", "train.scale=[0.5, 1.5]"])
    assert out["train"]["epochs"] == 5 and out["train"]["scale"] == [0.5, 1.5]
    assert cfg["train"]["epochs"] == 60
    with pytest.raises(KeyError):
        apply_overrides(cfg, ["train.epoch=5"])
