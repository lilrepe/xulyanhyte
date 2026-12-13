"""Manually pull/push the W&B state of one experiment.

    python -m hc18.tracking.sync_cli pull experiment=baseline
    python -m hc18.tracking.sync_cli push experiment=baseline

Runs already pull at start and push while running; use this to fetch results onto another
machine (e.g. to make figures) or to upload state produced with logging disabled.
"""

from __future__ import annotations

import logging
import sys

from hydra import compose, initialize_config_dir


def main() -> None:
    from hc18.pipeline.grid import CONFIG_DIR
    from hc18.pipeline.keys import stage_names
    from hc18.pipeline.runner import resolve_ids
    from hc18.tracking.artifact_sync import Syncer, pull_artifact

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if len(sys.argv) < 2 or sys.argv[1] not in ("pull", "push"):
        sys.exit(__doc__)
    action, overrides = sys.argv[1], sys.argv[2:]
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose("config", overrides=overrides)
    paths, _, keys, rid = resolve_ids(cfg)
    names = stage_names(keys, rid)
    if action == "pull":
        for name in names.values():
            pull_artifact(cfg.logger.entity, cfg.logger.project, name, paths.state / name)
        return
    import wandb

    run = wandb.init(project=cfg.logger.project, entity=cfg.logger.entity, job_type="sync",
                     name=f"sync-{rid}")  # fmt: skip
    syncer = Syncer(run, True, 0)
    for name in names.values():
        syncer.push(paths.state / name, force=True)
    run.finish()


if __name__ == "__main__":
    main()
