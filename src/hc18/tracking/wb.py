"""Weights & Biases run handling (optional: everything works with logger=disabled)."""

from __future__ import annotations

import logging
import os

from omegaconf import OmegaConf

log = logging.getLogger(__name__)


def init_run(cfg, run_id: str, job_type: str):
    """Start or resume the W&B run ``run_id``. Returns None when logging is disabled."""
    if not cfg.logger.enabled or cfg.logger.mode == "disabled":
        return None
    import wandb

    in_sweep = bool(os.environ.get("WANDB_SWEEP_ID"))
    run = wandb.init(
        project=cfg.logger.project,
        entity=cfg.logger.entity,
        mode=cfg.logger.mode,
        id=None if in_sweep else run_id,  # a sweep agent assigns its own run id
        resume=None if in_sweep else "allow",
        name=f"{cfg.run.name}-{run_id}",
        group=cfg.run.name,
        job_type=job_type,
        tags=list(cfg.logger.tags),
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    run.define_metric("fold")
    run.define_metric("fold/*", step_metric="fold")
    log.info("W&B run: %s", run.url)
    return run


def remote_run_done(cfg, run_id: str) -> bool:
    """True if a finished run with this id exists on W&B (used to skip grid points)."""
    if not cfg.logger.enabled or cfg.logger.mode != "online":
        return False
    import wandb

    try:
        api = wandb.Api()
        entity = cfg.logger.entity or api.default_entity
        run = api.run(f"{entity}/{cfg.logger.project}/{run_id}")
        return run.summary.get("status") == "done"
    except Exception:  # not found / offline
        return False
