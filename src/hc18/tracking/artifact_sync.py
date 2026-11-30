"""Cross-machine / cross-account state via W&B Artifacts.

Every stage directory (``state/<stage>-<key>/``) is mirrored to an artifact of the same
name with alias ``latest``. On start a run pulls the artifacts it needs, then skips units
whose files already exist. While running it pushes new files every ``interval_min`` and at
the end; W&B deduplicates by content digest, so only new files are uploaded.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

log = logging.getLogger(__name__)


def pull_artifact(entity: str | None, project: str, name: str, dest: Path) -> bool:
    """Download ``name:latest`` into ``dest`` without an active run. False if not found."""
    import wandb

    try:
        api = wandb.Api()
        art = api.artifact(f"{entity or api.default_entity}/{project}/{name}:latest")
    except Exception:
        log.info("no remote state for %s", name)
        return False
    dest.mkdir(parents=True, exist_ok=True)
    art.download(root=str(dest))
    log.info("pulled %s (%s)", name, art.version)
    return True


def _snapshot(d: Path) -> tuple[int, float]:
    files = [p for p in d.rglob("*") if p.is_file() and not p.name.endswith(".tmp")]
    return len(files), sum(p.stat().st_mtime for p in files)


class Syncer:
    def __init__(self, run, enabled: bool, interval_min: float) -> None:
        self.run = run
        mode = getattr(getattr(run, "settings", None), "mode", "online") if run else None
        self.enabled = bool(enabled and run is not None and mode == "online")
        self.interval_s = interval_min * 60
        self._dirs: dict[str, Path] = {}
        self._last_push: dict[str, float] = {}
        self._last_snap: dict[str, tuple[int, float]] = {}

    def pull(self, stage_dir: Path) -> None:
        """Download the latest remote copy of ``stage_dir`` (no-op if none exists)."""
        name = stage_dir.name
        self._dirs[name] = stage_dir
        if self.enabled and pull_artifact(self.run.entity, self.run.project, name, stage_dir):
            self._last_snap[name] = _snapshot(stage_dir)

    def push(self, stage_dir: Path, force: bool = False) -> None:
        name = stage_dir.name
        self._dirs[name] = stage_dir
        if not self.enabled or not stage_dir.exists():
            return
        snap = _snapshot(stage_dir)
        if snap[0] == 0 or (not force and snap == self._last_snap.get(name)):
            return
        import wandb

        art = wandb.Artifact(name, type="state")
        for p in stage_dir.rglob("*"):
            if p.is_file() and not p.name.endswith(".tmp"):
                art.add_file(str(p), name=p.relative_to(stage_dir).as_posix())
        self.run.log_artifact(art, aliases=["latest"])
        self._last_snap[name] = snap
        self._last_push[name] = time.monotonic()
        log.info("pushed %s (%d files)", name, snap[0])

    def maybe_push(self, stage_dir: Path) -> None:
        last = self._last_push.get(stage_dir.name)
        if last is None:
            self._last_push[stage_dir.name] = time.monotonic()
        elif time.monotonic() - last >= self.interval_s:
            self.push(stage_dir)

    def push_all(self) -> None:
        for d in list(self._dirs.values()):
            try:
                self.push(d)
            except Exception as exc:  # never lose the run because an upload failed
                log.warning("push of %s failed: %s", d.name, exc)
