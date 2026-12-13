"""Resumable ablation grids, shardable across machines.

    python -m hc18.pipeline.grid configs/grids/ablate_preprocess.yaml --shard 0/2 [overrides...]

A grid file has ``base`` overrides and ``axes`` (config key -> list of values); every
combination is one CV run. Each run has a deterministic id, so a grid point already
finished (locally or on W&B) is skipped: restart the same command anywhere to continue.
"""

from __future__ import annotations

import argparse
import itertools
import logging
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"
log = logging.getLogger(__name__)


def expand(grid_file: Path) -> list[list[str]]:
    spec = OmegaConf.load(grid_file)
    base = [str(x) for x in spec.get("base", [])]
    axes = OmegaConf.to_container(spec.get("axes", {}), resolve=True)
    keys = list(axes)
    return [base + [f"{k}={v}" for k, v in zip(keys, combo, strict=True)]
            for combo in itertools.product(*(axes[k] for k in keys))]  # fmt: skip


def main() -> None:
    from hc18.pipeline.runner import resolve_ids, run_cv
    from hc18.tracking.wb import remote_run_done

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("grid", type=Path)
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th grid point starting at i")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("overrides", nargs="*", help="extra Hydra overrides applied to every run")
    args = ap.parse_args()
    i, n = (int(x) for x in args.shard.split("/"))
    runs = [r for k, r in enumerate(expand(args.grid)) if k % n == i]
    log.info("grid %s shard %d/%d: %d runs", args.grid.name, i, n, len(runs))
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        for overrides in runs:
            cfg = compose("config", overrides=overrides + args.overrides)
            paths, _, _, rid = resolve_ids(cfg)
            done = (paths.state / f"eval-{rid}" / "summary.json").exists() or remote_run_done(
                cfg, rid
            )
            log.info("%s %s %s", "SKIP" if done else "RUN ", rid, " ".join(overrides))
            if not done and not args.dry_run:
                run_cv(cfg)  # exits with code 3 if the time budget runs out


if __name__ == "__main__":
    main()
