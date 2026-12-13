import ast
from pathlib import Path

import pytest

from hc18.utils.hashing import stable_hash
from hc18.utils.io import atomic_path, write_json

SRC = Path(__file__).resolve().parents[1] / "src"
FORBIDDEN = {
    "torch",
    "tensorflow",
    "keras",
    "timm",
    "onnx",
    "onnxruntime",
    "jax",
    "flax",
    "segmentation_models_pytorch",
    "monai",
    "transformers",
}


def test_stable_hash_ignores_key_order():
    assert stable_hash({"a": 1, "b": [1, 2]}) == stable_hash({"b": [1, 2], "a": 1})
    assert stable_hash({"a": 1}) != stable_hash({"a": 2})


def test_upstream_key_does_not_depend_on_downstream_config():
    from hc18.pipeline.keys import stage_keys

    base = {
        "data": {"scale": 0.5}, "preprocess": {"name": "clahe"}, "features": {"name": "basic"},
        "sampling": {"per_image": 100}, "classifier": {"name": "lightgbm"},
        "geometry": {"fit": {"ransac_threshold": 2.0}},
        "run": {"seed": 0, "max_images_per_fold": None},
    }  # fmt: skip
    changed = {**base, "geometry": {"fit": {"ransac_threshold": 3.0}}}
    k1, k2 = stage_keys(base, "v1"), stage_keys(changed, "v1")
    assert k1["samples"] == k2["samples"] and k1["model"] == k2["model"]
    assert k1["geometry"] != k2["geometry"]


def test_atomic_write_leaves_nothing_on_failure(tmp_path):
    target = tmp_path / "unit.json"
    with pytest.raises(RuntimeError):
        with atomic_path(target) as tmp:
            tmp.write_text("half")
            raise RuntimeError("simulated disconnect")
    assert not target.exists() and not list(tmp_path.iterdir())
    write_json(target, {"ok": 1})
    assert target.exists()


def test_deep_learning_imports_only_in_hc18_dl():
    """The classical pipeline must keep running without torch; DL code lives in src/hc18/dl."""
    bad = []
    for py in SRC.rglob("*.py"):
        if "dl" in py.relative_to(SRC / "hc18").parts[:1]:
            continue
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            bad += [f"{py.name}: {n}" for n in names if n.split(".")[0] in FORBIDDEN]
    assert not bad, f"deep-learning imports outside src/hc18/dl: {bad}"
