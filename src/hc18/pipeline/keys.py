"""Chained cache keys: each stage key hashes its own config plus the key of the stage before.

Changing a downstream setting (e.g. the RANSAC threshold) changes only the downstream keys,
so all upstream work (samples, models, probability maps) is reused. Bump a STAGE_VERSION
when the code of a stage changes in a way that invalidates its old outputs.
"""

from __future__ import annotations

from hc18.utils.hashing import stable_hash

STAGE_VERSION = {"samples": 1, "model": 1, "geometry": 1}


def stage_keys(cfg, splits_version: str) -> dict[str, str]:
    samples = stable_hash(
        "samples", STAGE_VERSION["samples"], cfg["data"]["scale"], cfg["preprocess"],
        cfg["features"], cfg["sampling"], cfg["run"]["seed"],
    )  # fmt: skip
    model = stable_hash(
        "model", STAGE_VERSION["model"], samples, cfg["classifier"], splits_version,
        cfg["run"]["seed"], cfg["run"]["max_images_per_fold"],  # a subset trains a different model
    )  # fmt: skip
    geometry = stable_hash("geometry", STAGE_VERSION["geometry"], model, cfg["geometry"])
    return {"samples": samples, "model": model, "geometry": geometry}


def stage_names(keys: dict[str, str], rid: str) -> dict[str, str]:
    """Directory (and W&B artifact) name of every stage."""
    return {
        "samples": f"samples-{keys['samples'][:16]}",
        "model": f"model-{keys['model'][:16]}",
        "probmap": f"probmap-{keys['model'][:16]}",  # produced by the models of that key
        "geometry": f"geometry-{keys['geometry'][:16]}",
        "eval": f"eval-{rid}",
    }


def run_id(keys: dict[str, str], cfg) -> str:
    """Deterministic W&B run id: the same experiment resumes the same run on any machine."""
    scope = {"folds": cfg["run"]["folds"], "max_images_per_fold": cfg["run"]["max_images_per_fold"]}
    return "r-" + stable_hash(keys["geometry"], scope, length=12)
