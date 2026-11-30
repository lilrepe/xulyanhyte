"""Single entrypoint: python -m hc18.cli task=<cv|test|figures> experiment=<name> [overrides]

Prefer the wrappers in scripts/*.sh, which also set up caches and environment variables.
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig


@hydra.main(config_path="../../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    if cfg.task == "cv":
        from hc18.pipeline.runner import run_cv

        run_cv(cfg)
    elif cfg.task == "test":
        from hc18.pipeline.runner import run_test

        run_test(cfg)
    elif cfg.task == "figures":
        from hc18.viz.figures import make_figures

        make_figures(cfg)
    else:
        raise ValueError(f"unknown task '{cfg.task}' (cv | test | figures)")


if __name__ == "__main__":
    main()
