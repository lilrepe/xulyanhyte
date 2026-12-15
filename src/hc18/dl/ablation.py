"""Ablation table: every finished run against the baseline, image by image.

    python -m hc18.dl.ablation [--baseline unet_r34] [--runs a,b,...] [--zip results.zip]

Reads reports/tables/<run>_summary.json and <run>_per_image.csv (written by
``python -m hc18.dl report``), writes reports/tables/ablation.csv and ablation.md, and prints the
Markdown table. The paired columns compare the same images: delta = ADF(run) - ADF(baseline)
per image, mean with a 95 % bootstrap CI that resamples exams (images of one exam are not
independent), and the Wilcoxon signed-rank p-value. A CI that crosses 0 means "no measurable
difference", whatever the means say.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from hc18.eval.aggregate import bootstrap_ci

DEFAULT_RUNS = ["unet_r34", "unet_r34_psw", "unet_r34_hcloss", "unet_r34_ellipse",
                "unet_r34_levelset", "unet_r34_film", "unet_r34_usaug", "unet_r34_full"]  # fmt: skip
COLUMNS = ["n", "adf_mean", "adf_std", "adf_median", "adf_p95", "df_mean", "dice_mean", "hd_mean",
           "failure_rate", "t1_adf_mean", "t2_adf_mean", "t3_adf_mean", "review_rate",
           "unc_spearman", "unc_auroc_gt5mm", "adf_at_coverage_90"]  # fmt: skip


def paired(run: pd.DataFrame, base: pd.DataFrame) -> dict:
    m = run[["filename", "group", "adf_mm"]].merge(
        base[["filename", "adf_mm"]], on="filename", suffixes=("", "_base")
    )
    if m.empty:
        return {}
    d = (m.adf_mm - m.adf_mm_base).to_numpy()
    lo, hi = bootstrap_ci(d, m.group.astype(str).to_numpy())
    p = float("nan")
    if np.any(d != 0):
        from scipy.stats import wilcoxon

        p = float(wilcoxon(d).pvalue)
    return {"n_paired": len(m), "delta_adf": float(d.mean()), "delta_ci95_low": lo,
            "delta_ci95_high": hi, "wilcoxon_p": p,
            "better_images": float((d < 0).mean())}  # fmt: skip


def build_table(tables: Path, runs: list[str], baseline: str) -> pd.DataFrame:
    base_path = tables / f"{baseline}_per_image.csv"
    base = pd.read_csv(base_path) if base_path.exists() else None
    rows = []
    for run in runs:
        s_path = tables / f"{run}_summary.json"
        if not s_path.exists():
            continue
        s = json.loads(s_path.read_text(encoding="utf-8"))
        row = {"run": run, **{c: s.get(c, np.nan) for c in COLUMNS}}
        per_image = tables / f"{run}_per_image.csv"
        if base is not None and run != baseline and per_image.exists():
            row.update(paired(pd.read_csv(per_image), base))
        rows.append(row)
    return pd.DataFrame(rows)


def _f(v, fmt: str) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, fmt)


def to_markdown(df: pd.DataFrame, baseline: str) -> str:
    head = ("| Run | ADF (mm) | Trung vị | T1 / T2 / T3 | Lỗi > 10 mm | Dice | Δ ADF so với "
            f"{baseline} (CI95) | p Wilcoxon | Spearman bất định | ADF @ 90 % |")  # fmt: skip
    lines = [head, "|---|---:|---:|---|---:|---:|---|---:|---:|---:|"]
    for r in df.to_dict("records"):
        delta = "mốc so sánh" if r["run"] == baseline else (
            f"{_f(r.get('delta_adf'), '+.3f')} ({_f(r.get('delta_ci95_low'), '+.3f')} … "
            f"{_f(r.get('delta_ci95_high'), '+.3f')})"
        )  # fmt: skip
        lines.append(
            f"| `{r['run']}` | {_f(r['adf_mean'], '.3f')} ± {_f(r['adf_std'], '.2f')} | "
            f"{_f(r['adf_median'], '.2f')} | {_f(r['t1_adf_mean'], '.2f')} / "
            f"{_f(r['t2_adf_mean'], '.2f')} / {_f(r['t3_adf_mean'], '.2f')} | "
            f"{_f(100 * r['failure_rate'], '.1f')} % | {_f(100 * r['dice_mean'], '.2f')} | {delta} | "
            f"{_f(r.get('wilcoxon_p'), '.3f')} | {_f(r['unc_spearman'], '+.2f')} | "
            f"{_f(r['adf_at_coverage_90'], '.2f')} |"
        )  # fmt: skip
    return "\n".join(lines)


def zip_results(reports: Path, runs: list[str], out: Path) -> Path:
    """Tables, figures, submissions and logs of ``runs`` (no checkpoints) in one zip."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(reports.rglob("*")):
            if not p.is_file() or p == out:
                continue
            rel = p.relative_to(reports).as_posix()
            keep = rel.startswith("tables/ablation") or any(run in rel for run in runs)
            if keep:
                z.write(p, rel)
    return out


def main(argv: list[str] | None = None) -> int:
    from hc18.dl.config import DLPaths

    ap = argparse.ArgumentParser(prog="python -m hc18.dl.ablation", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--baseline", default="unet_r34")
    ap.add_argument("--runs", default=",".join(DEFAULT_RUNS))
    ap.add_argument("--zip", default=None, help="also pack the results into this zip file")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    reports = DLPaths.from_env().reports
    tables = reports / "tables"
    runs = [r for r in args.runs.split(",") if r]
    df = build_table(tables, runs, args.baseline)
    if df.empty:
        print(f"Chưa có run nào xong trong {tables}")
        return 1
    tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / "ablation.csv", index=False)
    md = to_markdown(df, args.baseline)
    (tables / "ablation.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    missing = [r for r in runs if r not in set(df.run)]
    if missing:
        print("\nChưa xong:", ", ".join(missing))
    if args.zip:
        out = zip_results(reports, runs, Path(args.zip).resolve())
        print(f"\nĐã đóng gói kết quả: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
