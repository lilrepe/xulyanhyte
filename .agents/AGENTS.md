# AGENTS.md

Shared instructions for coding agents (Claude Code, Codex, Gemini CLI, ...) working in this repository. All paths below are relative to the repository root (`btl/`), not to this folder.

## Agent coordination

Several agents (for example `claude` and `codex`) work in this repo. They coordinate through `.agents/CONTEXT.md`:

- Read `.agents/CONTEXT.md` before you start a task. Read it again right before you write to it, because another agent may have added entries since.
- Write only by appending a new entry at the bottom, using the format given in that file. Sign each entry with your own agent name. Codex must use exactly `codex` in the heading of every entry it adds.
- Never edit or delete another agent's entry. To answer a request or close it, add a new entry that references the earlier one by its heading.
- Put durable project rules in this file. CONTEXT.md is for handoffs, requests, decisions and status updates.

## Current state

Python package `src/hc18` (uv, Python 3.12, Hydra configs in `configs/`, W&B). Bash scripts in `scripts/` are the only entrypoints; each sources `scripts/_env.sh`, which keeps all caches in `.cache/` next to the repo (the laptop's C: drive is nearly full) and picks `.venv` python (or `$HC18_PY` on Colab/Kaggle).

- Setup: `bash scripts/setup_env.sh` (needs uv), then `bash scripts/download_data.sh`
- Lint + tests: `bash scripts/lint_test.sh` (single test: `bash scripts/lint_test.sh tests/test_geometry.py::test_ransac_ignores_30_percent_outliers`)
- End-to-end check: `bash scripts/smoke_test.sh` (30 images, W&B off; the 2nd run must compute 0 units)
- Run: `bash scripts/run_experiment.sh experiment=baseline [overrides]`; grids: `bash scripts/run_grid.sh configs/grids/<x>.yaml --shard i/n`; figures: `bash scripts/make_figures.sh experiment=<x>`; test submission: `bash scripts/make_submission.sh`
- Full command list: `docs/SETUP.md`; cloud: `docs/CLOUD_RUNBOOK.md`.

Architecture that spans files:
- `pipeline/runner.py` runs stages samples → model (per fold) → probmap → geometry → eval. Each unit is one file written atomically (`utils/io.py`) and skipped if present.
- Stage directories are `data/interim/state/<stage>-<key>/`, keyed by chained config hashes (`pipeline/keys.py`). Bump `STAGE_VERSION` there when you change a stage's code in a way that invalidates cached outputs.
- `tracking/artifact_sync.py` mirrors each stage dir to a W&B artifact of the same name. A run pulls first and pushes periodically; that is how Colab/Kaggle runs resume across sessions and accounts. W&B run ids are deterministic (`pipeline/keys.py:run_id`).
- Implementations are chosen by name through registries (`preprocess`, `features`, `pixelclf/models.py`, `geometry/hypotheses.py`, `viz/figures.py`); add a new technique by registering a function and adding a YAML file in the matching `configs/` group.
- Report figures come only from `viz/figures.py` (`@figure("id")`), never hand-made.
- `tests/test_infra.py::test_no_deep_learning_imports_in_src` enforces the no-DL rule.

## Project

This is the group assignment (BTL) for course **ET4500E, Medical Image Processing** (HUST, semester 2026.1). The group chose **topic 4: fetal head circumference (HC) measurement on 2D ultrasound**, using the [HC18 grand-challenge](https://hc18.grand-challenge.org/) dataset.

The research plan is `docs/HC18_RESEARCH_PLAN.md`, written in Vietnamese. Read it before designing anything. Its key points:

- **Hard constraint from the instructor:** no deep learning. That rules out CNNs, Transformers and Mamba/state-space models, and also features taken from pretrained networks. Allowed: classical image processing, classical ML (Random Forest, Extra Trees, LightGBM, CatBoost) and geometric optimization. The instructor's goal is that every step can be explained.
- **Comparison models are the exception (decided 2026-12-01, instructor agreed):** the group's model must stay DL-free, but it is compared against unrestricted SOTA models (nnU-Net v2, U-Net, DAG V-Net, SAMUS, MedSAM, FetalCLIP). Those live only in `compare/` with their own environment and must never be imported from `src/hc18`. They must use the same `configs/splits/folds_v1.csv` folds and the same `hc18.eval` metrics. See `papers.md` section 4.
- **Baseline to beat:** van den Heuvel et al., PLoS ONE 2018 (System C): Haar features → Random Forest → Hough (head centre) → dynamic programming in polar coordinates → ellipse fit. On the 335 test images it scores ADF 2.8 ± 3.3 mm, HD 2.0 ± 1.6 mm and Dice 97.0 ± 2.8%. Most of its error comes from trimester-1 cases and a few gross failures.
- **Deep-learning SOTA on HC18:** about 1.75–1.97 mm MAE. Do not claim "beats SOTA" unless the opponent, dataset and protocol have been verified as equivalent.

## Pipeline design

The planned pipeline is in section 5 of the plan; none of it is implemented yet. Each stage should be a swappable module, because the evaluation relies on per-component ablations. Where possible, map each technique to a course chapter so it can be justified in the report. The chapter slides (`ET4500E_Chap*.html`) are kept outside this repo, in the parent folder `xlayt/`:

- Ch2: denoising/artifacts
- Ch3: enhancement
- Ch4: ROI and segmentation
- Ch5: shape analysis
- Ch6: texture
- Ch7: classification

## Data and evaluation rules

- HC18 has 999 training images with ellipse-outline annotations, and 335 test images whose labels are hidden. Results on the test set come only from submitting to grand-challenge. All images are 800×540, and the pixel size for each image is given in the CSV.
- Annotations are ellipse *outlines*; fill them before computing region metrics. Check which side of the bright skull band (inner, middle or outer) the annotation follows, because a few pixels of bias costs several mm.
- Compute HC from the fitted ellipse's semi-axes with the Ramanujan approximation. Convert to mm only after undoing any resize or crop.
- Split folds so that images from the same exam stay in the same fold. Fit features, priors, tuning and calibration only on the training part of each fold. Do not tune against the test leaderboard.
- Primary metric: absolute HC difference (ADF/MAE) in mm. Also report signed difference, median, P95, Dice, Hausdorff, failure rate and runtime, broken down **per trimester**.
- Do not commit the dataset or large outputs.

## Conventions

The group's documents are written in Vietnamese. Keep that language when editing them.
