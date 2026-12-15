import math
import zipfile
from pathlib import Path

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


# ------------------------------------------------- options of docs/DE_XUAT_CAI_TIEN.md
AUG = dict(hflip=0.5, rotate_deg=20, scale=[0.85, 1.15], translate=0.08, brightness=0.15,
           contrast=[0.8, 1.2], gamma=[0.7, 1.4], noise_std=0.02)  # fmt: skip


def _ellipse_batch(h=96, w=128):
    small = Ellipse(64.2, 47.5, 38.0, 27.0, 0.4)
    y = torch.from_numpy(ellipse_mask(small, (h, w)).astype(np.float32))[None, None]
    return small, y


def test_soft_moments_give_the_hc_of_a_filled_ellipse():
    from hc18.dl.losses import ramanujan, soft_moments

    e, y = _ellipse_batch()
    hc = float(ramanujan(*soft_moments(y).axes())[0])
    assert abs(hc / ramanujan_perimeter(e.a, e.b) - 1) < 5e-3


def test_rendered_moment_ellipse_matches_the_mask_and_is_unbiased():
    """The soft edge leaves a constant Dice floor, but the loss is lowest at the true size, so
    it does not bias the HC."""
    from hc18.dl.losses import Moments, render_ellipse, soft_dice_per_image, soft_moments

    _, y = _ellipse_batch()
    m = soft_moments(y)
    r = render_ellipse(m, *y.shape[2:])
    assert float(soft_dice_per_image((r > 0.5).float(), y)[0]) > 0.995
    losses = {}
    for k in (0.98, 0.99, 1.0, 1.01, 1.02):
        mk = Moments(m.cx, m.cy, m.sxx * k * k, m.syy * k * k, m.sxy * k * k)
        losses[k] = float(1 - soft_dice_per_image(render_ellipse(mk, *y.shape[2:]), y)[0])
    assert min(losses, key=losses.get) == 1.0


def test_default_loss_equals_the_original_bce_dice():
    import torch.nn.functional as F

    from hc18.dl.losses import total_loss

    _, y = _ellipse_batch()
    y = y.repeat(3, 1, 1, 1)
    logits = torch.randn_like(y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum(dim=(1, 2, 3))
    dice = (2 * inter + 1) / (p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3)) + 1)
    old = F.binary_cross_entropy_with_logits(logits, y) + (1 - dice).mean()
    new, parts = total_loss(logits, y, torch.ones(3), None, epoch=10)
    assert torch.allclose(old, new, atol=1e-6) and set(parts) == {"base"}


def test_shape_losses_have_finite_gradients_and_vanish_at_the_target():
    from hc18.dl.losses import total_loss

    cfg = type("L", (), dict(ps_weight=True, hc_weight=0.1, hc_beta_mm=1.0, hc_scale_mm=10.0,
                             ellipse_weight=0.5, ellipse_tau_px=1.0, shape_start_epoch=0,
                             levelset_weight=0.5, levelset_scale_px=10.0))  # fmt: skip
    _, y = _ellipse_batch()
    out = torch.randn(1, 2, *y.shape[2:], requires_grad=True)
    loss, parts = total_loss(out, y, torch.tensor([0.2]), cfg, epoch=0, mm_ref=0.2)
    loss.backward()
    assert torch.isfinite(out.grad).all() and {"hc_mm", "ellipse", "levelset"} <= set(parts)
    perfect = torch.cat([(y * 2 - 1) * 20, torch.zeros_like(y)], dim=1)
    _, parts = total_loss(perfect, y, torch.tensor([0.2]), cfg, epoch=0, mm_ref=0.2)
    assert parts["hc_mm"] < 0.05 and parts["ellipse"] < 0.05  # soft-edge floor ~0.04 here


def test_level_target_is_positive_inside_and_negative_outside():
    from hc18.dl.losses import level_target

    e, y = _ellipse_batch()
    t = level_target(y, 10.0)[0, 0]
    assert t[int(e.cy), int(e.cx)] > 0.9 and t[2, 2] < -0.9


def test_new_augment_options_off_keep_the_old_random_stream():
    from hc18.dl.augment import augment

    old = type("A", (), AUG)
    new = type("A", (), {**AUG, "speckle_std": 0.0, "shadow_p": 0.0})
    x, y = torch.rand(4, 1, 64, 96), (torch.rand(4, 1, 64, 96) > 0.5).float()
    a = augment(x, y, old, torch.Generator().manual_seed(3))
    b = augment(x, y, new, torch.Generator().manual_seed(3), return_zoom=True)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and b[2].shape == (4,)


def test_acoustic_shadow_darkens_part_of_the_image():
    from hc18.dl.augment import augment

    cfg = type("A", (), {**AUG, "brightness": 0, "contrast": [1, 1], "gamma": [1, 1],
                         "noise_std": 0, "speckle_std": 0.0, "shadow_p": 1.0})  # fmt: skip
    x, y = torch.full((2, 1, 64, 96), 0.8), torch.zeros(2, 1, 64, 96)
    xa, _ = augment(x, y, cfg, torch.Generator().manual_seed(0))
    assert float(xa.min()) < 0.5 and 0 <= float(xa.min()) and float(xa.max()) <= 1


def test_film_and_coordconv_start_as_the_plain_network():
    from hc18.dl.model import UNetResNet

    torch.manual_seed(0)
    x, mm = torch.rand(2, 1, 64, 96), torch.tensor([0.1, 0.3])
    net = UNetResNet(pretrained=False, film_ps=True).eval()
    with torch.no_grad():
        with_film = net(x, mm)
        net.film = None
        assert torch.allclose(with_film, net(x), atol=1e-6)

    cc = UNetResNet(pretrained=False, coordconv=True).eval()
    plain = UNetResNet(pretrained=False).eval()
    state = cc.state_dict()
    state["stem.0.weight"] = state["stem.0.weight"][:, :3]
    plain.load_state_dict(state)
    with torch.no_grad():
        assert torch.allclose(cc(x), plain(x), atol=1e-5)
    aux = UNetResNet(pretrained=False, aux_levelset=True).eval()
    with torch.no_grad():
        assert aux(x).shape == (2, 2, 64, 96)


def test_uncertainty_members_do_not_change_the_prediction():
    from hc18.dl.model import UNetResNet
    from hc18.dl.train import predict_net

    torch.manual_seed(0)
    net = UNetResNet(pretrained=False).eval()
    images = (torch.rand(3, 64, 96) * 255).to(torch.uint8)
    idx, dev = np.arange(3), torch.device("cpu")
    ((_, p0, none),) = predict_net([net], images, idx, dev, tta=True)
    ((_, p1, hc),) = predict_net([net], images, idx, dev, tta=True, unc_shifts=[8])
    assert none is None and torch.equal(p0, p1) and hc.shape == (3, 3)


def test_config_extends_and_rejects_unknown_keys(tmp_path):
    from hc18.dl.config import load_config

    cfg = load_config("configs/dl/unet_r34_full.yaml")
    assert cfg.run_name == "unet_r34_full" and cfg.loss.hc_weight == 0.1
    assert cfg.train.epochs == 60 and cfg.model.film_ps is True
    bad = tmp_path / "bad.yaml"
    bad.write_text("extends: " + str((Path("configs/dl/unet_r34.yaml")).resolve()) +
                   "\nloss:\n  hc_wieght: 1\n")  # fmt: skip
    with pytest.raises(KeyError):
        load_config(bad)


def test_every_experiment_config_loads():
    from hc18.dl.config import load_config

    for p in sorted(Path("configs/dl").glob("*.yaml")):
        cfg = load_config(p)
        assert cfg.run_name == p.stem, p


def test_auroc_and_risk_coverage():
    import pandas as pd

    from hc18.dl.report import auroc, uncertainty_summary

    assert auroc(np.array([0.1, 0.2, 0.9, 0.8]), np.array([False, False, True, True])) == 1.0
    df = pd.DataFrame({"hc_std_mm": np.arange(1, 11) / 10, "adf_mm": [1.0] * 8 + [9.0] * 2})
    s = uncertainty_summary(df)
    assert s["unc_auroc_gt5mm"] == 1.0 and s["adf_at_coverage_80"] < df.adf_mm.mean()


def test_ablation_table_pairs_images_with_the_baseline(tmp_path):
    import json

    import pandas as pd

    from hc18.dl.ablation import build_table, to_markdown, zip_results

    tables = tmp_path / "tables"
    tables.mkdir()
    rng = np.random.default_rng(0)
    names = [f"{i:03d}_HC.png" for i in range(40)]
    base_adf = rng.uniform(0.5, 4, 40)
    for run, adf in (("base", base_adf), ("better", base_adf - 0.5)):
        pd.DataFrame({"filename": names, "group": [n[:3] for n in names], "adf_mm": adf}).to_csv(
            tables / f"{run}_per_image.csv", index=False
        )
        s = {"n": 40, "adf_mean": float(adf.mean()), "adf_std": 1.0, "adf_median": 1.0,
             "failure_rate": 0.0, "dice_mean": 0.98, "t1_adf_mean": 1.0}  # fmt: skip
        (tables / f"{run}_summary.json").write_text(json.dumps(s), encoding="utf-8")
    (tmp_path / "figures" / "better").mkdir(parents=True)
    (tmp_path / "figures" / "better" / "a.png").write_bytes(b"x")
    (tmp_path / "figures" / "other").mkdir()
    (tmp_path / "figures" / "other" / "b.png").write_bytes(b"x")

    df = build_table(tables, ["base", "better", "missing"], "base")
    assert list(df.run) == ["base", "better"]
    r = df.set_index("run").loc["better"]
    assert abs(r.delta_adf + 0.5) < 1e-9 and r.delta_ci95_high < 0 and r.better_images == 1.0
    assert "mốc so sánh" in to_markdown(df, "base")
    with zipfile.ZipFile(zip_results(tmp_path, ["base", "better"], tmp_path / "r.zip")) as z:
        names_in_zip = set(z.namelist())
    assert "figures/better/a.png" in names_in_zip and "figures/other/b.png" not in names_in_zip


def test_absurd_ransac_refit_is_rejected(monkeypatch):
    """A needle ellipse from RANSAC (seen on an untrained network) must not become the answer."""
    import hc18.dl.measure as meas

    monkeypatch.setattr(meas, "fit_ransac",
                        lambda pts, threshold: (Ellipse(400, 270, 1.2e6, 1.0, 0.0), None))  # fmt: skip
    prob = ellipse_mask(GT, (540, 800)).astype(np.float32)
    prob[200:330, 600:720] = 1.0  # fails region_dice, so RANSAC runs
    m = meas.measure(prob, 0.12, MEASURE)
    assert m.method == "moments_unchecked" and m.review
    assert hc_mm(m.ellipse, 0.12) < 400
