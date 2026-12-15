"""python -m hc18.dl <command> [options] [key.sub=value ...]

    train    train the listed folds (resumes), then evaluate each on its held-out fold
    report   gather the out-of-fold results: summary, tables, figures
    test     predict the hidden test set with the ensemble of the trained folds
    all      train + report + test

Exit code 3 means "stopped at --time-budget-min, run the same command again to continue".
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from hc18.dl.config import DEFAULT_CONFIG, DLPaths, load_config

EXIT_BUDGET = 3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hc18.dl", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("command", choices=["train", "report", "test", "all"])
    ap.add_argument("overrides", nargs="*", help="config overrides, e.g. train.epochs=40")
    ap.add_argument("--config", default=None,
                    help=f"YAML file, or the name of one in configs/dl/ such as unet_r34_psw "
                         f"(default {DEFAULT_CONFIG})")  # fmt: skip
    ap.add_argument("--folds", default="0,1,2,3,4", help="comma-separated, e.g. 0,1")
    ap.add_argument(
        "--limit", type=int, default=None, help="use only the first N images (smoke test)"
    )
    ap.add_argument("--time-budget-min", type=float, default=0, help="stop cleanly after N minutes")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # Vietnamese output on a Windows console
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folds = [int(k) for k in str(args.folds).split(",") if k.strip()]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout, force=True)  # fmt: skip

    from hc18.dl.data import load_cached
    from hc18.dl.train import Budget, BudgetExceeded, evaluate_fold, predict_test, train_fold

    paths = DLPaths.from_env()
    cfg = load_config(resolve_config(args.config, paths.root), args.overrides)
    run_dir = paths.runs / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(_dump(cfg), encoding="utf-8")
    shape = (cfg.input.height, cfg.input.width)
    if shape[0] % 32 or shape[1] % 32:
        ap.error("input.width and input.height must be multiples of 32")
    budget = Budget(args.time_budget_min)
    log = logging.getLogger("hc18.dl")

    try:
        if args.command in ("train", "all"):
            splits = pd.read_csv(paths.splits)
            data = load_cached(paths.raw, paths.cache, "train", *shape, limit=args.limit)
            for k in folds:
                train_fold(cfg, run_dir, k, data, splits, budget)
                evaluate_fold(cfg, run_dir, k, data, splits)
        if args.command in ("report", "all"):
            from hc18.dl.report import format_summary, make_report

            s = make_report(
                cfg.run_name, run_dir, pd.read_csv(paths.splits), paths.raw, paths.reports
            )
            print(format_summary(s))
        if args.command in ("test", "all"):
            data = load_cached(paths.raw, paths.cache, "test", *shape, limit=args.limit)
            out = paths.reports / "submissions" / f"{cfg.run_name}_test.csv"
            predict_test(cfg, run_dir, folds, data, out)
            log.info("submission file: %s (%d rows)", out, len(data.filenames))
    except BudgetExceeded:
        log.warning("time budget reached: run the same command again to continue")
        return EXIT_BUDGET
    return 0


def resolve_config(name: str | None, root: Path) -> Path:
    """None -> the default config; a bare name -> configs/dl/<name>.yaml; else a path."""
    if not name:
        return root / DEFAULT_CONFIG
    p = Path(name)
    if p.suffix not in (".yaml", ".yml"):
        p = root / "configs" / "dl" / f"{name}.yaml"
    elif not p.is_absolute() and not p.exists():
        p = root / p
    if not p.exists():
        raise FileNotFoundError(f"config not found: {p}")
    return p


def _dump(cfg) -> str:
    import yaml

    def plain(x):
        return {k: plain(v) for k, v in x.items()} if isinstance(x, dict) else x

    return yaml.safe_dump(plain(cfg), sort_keys=False, allow_unicode=True)


if __name__ == "__main__":
    sys.exit(main())
