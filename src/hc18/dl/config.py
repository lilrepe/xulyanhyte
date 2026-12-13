"""YAML config with ``a.b=value`` command-line overrides, and the folders a run writes to."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = "configs/dl/unet_r34.yaml"


class Cfg(dict):
    """dict with attribute access (cfg.train.lr)."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return Cfg(value) if isinstance(value, dict) and not isinstance(value, Cfg) else value


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like key.sub=value, got '{item}'")
        key, raw = item.split("=", 1)
        *parents, leaf = key.split(".")
        node = cfg
        for p in parents:
            if not isinstance(node.get(p), dict):
                raise KeyError(f"unknown config key '{key}'")
            node = node[p]
        if leaf not in node:
            raise KeyError(f"unknown config key '{key}'")
        node[leaf] = yaml.safe_load(raw)
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None) -> Cfg:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return _wrap(apply_overrides(cfg, overrides or []))


def _wrap(d: Any) -> Any:
    if isinstance(d, dict):
        return Cfg({k: _wrap(v) for k, v in d.items()})
    return d


@dataclass(frozen=True)
class DLPaths:
    root: Path
    raw: Path
    cache: Path
    runs: Path  # checkpoints and per-fold results; on Colab this lives on Google Drive
    reports: Path
    splits: Path

    @classmethod
    def from_env(cls) -> DLPaths:
        """HC18_ROOT, HC18_DATA_DIR, HC18_CACHE_DIR, HC18_RUNS_DIR, HC18_REPORTS_DIR,
        HC18_SPLITS override the defaults (all relative to the repo root)."""
        root = Path(os.environ.get("HC18_ROOT", ".")).resolve()

        def env(name: str, default: str) -> Path:
            p = Path(os.environ.get(name, default))
            return p if p.is_absolute() else root / p

        return cls(
            root=root,
            raw=env("HC18_DATA_DIR", "data") / "raw",
            cache=env("HC18_CACHE_DIR", ".cache"),
            runs=env("HC18_RUNS_DIR", "models/dl"),
            reports=env("HC18_REPORTS_DIR", "reports"),
            splits=env("HC18_SPLITS", "configs/splits/folds_v1.csv"),
        )
