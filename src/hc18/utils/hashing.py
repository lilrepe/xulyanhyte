"""Stable hashing of configs, used for cache keys and deterministic W&B run ids."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any


def _to_plain(obj: Any) -> Any:
    """Convert OmegaConf containers / tuples / paths into JSON-friendly plain objects."""
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf

        if isinstance(obj, DictConfig | ListConfig):
            return OmegaConf.to_container(obj, resolve=True)
    except ImportError:  # omegaconf is optional for pure-geometry use
        pass
    if isinstance(obj, Mapping):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_to_plain(v) for v in obj]
    return obj


def stable_hash(*parts: Any, length: int = 40) -> str:
    """sha1 of the canonical JSON of ``parts`` (key order does not matter)."""
    payload = json.dumps([_to_plain(p) for p in parts], sort_keys=True, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:length]
