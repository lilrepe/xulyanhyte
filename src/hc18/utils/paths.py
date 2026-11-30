"""Resolve project folders from the config (env vars override, see scripts/_env.sh)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path
    data: Path
    cache: Path
    state: Path
    reports: Path
    splits: Path

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def figures(self) -> Path:
        return self.reports / "figures"

    @property
    def tables(self) -> Path:
        return self.reports / "tables"

    @property
    def submissions(self) -> Path:
        return self.reports / "submissions"

    @classmethod
    def from_cfg(cls, p) -> Paths:
        root = Path(p.root).resolve()

        def res(x: str) -> Path:
            q = Path(x)
            return (q if q.is_absolute() else root / q).resolve()

        return cls(
            root=root,
            data=res(p.data_dir),
            cache=res(p.cache_dir),
            state=res(p.state_dir),
            reports=res(p.reports_dir),
            splits=res(p.splits_file),
        )
