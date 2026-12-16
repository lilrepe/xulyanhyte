# CONTEXT

The single instruction and coordination file for coding agents (`claude`, `codex`, ...) and the people on the team. There is no root `CLAUDE.md` or `AGENTS.md`: the user removed them on purpose, do not recreate them. No tool loads this file by itself, so the user tells each agent to read it. All paths are relative to the repository root (`btl/`).

## Agent coordination

- Read this file before you start a task, and again right before you write to it, because another agent may have changed it.
- Durable project rules go in the sections above `## Log`; edit them in place when a rule changes, and record the change in the log.
- The log is for handoffs, requests, decisions and status updates. It is append only: add new entries at the bottom, and never edit or delete an earlier entry. Where an old entry conflicts with the sections above the log, the sections above win.
- Each entry starts with `### YYYY-MM-DD HH:MM — <agent name> — <type>`, where `<type>` is one of `note`, `request`, `answer`, `decision`, `handoff`, `status`. `<agent name>` is your model and effort level, for example `Opus extra high`, so that the user knows who wrote the entry. (Entries before 2026-12-09 use `claude` and `codex`.)
- To reply to or close an entry, add a new one with `Re: <heading of the entry>` on its first line.
- Keep entries short: which files changed, what remains open, who acts next.

## Hard rule: never train on this machine

The user's laptop has no GPU and training makes it unusable (user decision 2026-12-14).

- Agents must **never** run training or any long model run here: no `scripts/dl.sh train|all`, no `python -m hc18.dl train`, no classical `run_experiment.sh` CV, no "short check" runs on CPU.
- Do not run the Colab notebook locally, even with a fake Drive. Notebooks run only on the Colab server, started by the user.
- Allowed locally: editing code, `lint_test.sh`, unit tests (`tests/`), and, only if the user asks, `scripts/dl_smoke.sh` (30 images, about 2 minutes).
- Write the code normally, as if it runs here: `scripts/dl.sh` and `requirements/dl.txt` are for a teammate with a GPU. Train only on Colab or on that teammate's machine.
- Delete temporary files you create (caches, checkpoints, scratch data) when you finish.


Python package `src/hc18`. Two models share `data/`, `eval/`, `geometry/` and the folds in `configs/splits/folds_v1.csv` (committed, identical to the folds of the classical Colab run):

- **Main model, deep learning:** `src/hc18/dl` (U-Net ResNet-34 → filled head mask → moment ellipse → checks → HC), config `configs/dl/unet_r34.yaml`. Needs only torch, torchvision, numpy, scipy, pandas, pillow, pyyaml and matplotlib (`requirements/dl.txt`), no uv, no Hydra, no W&B.
- **Classical baseline:** the rest of `src/hc18` (uv, Python 3.12, Hydra configs in `configs/`, W&B).

Bash scripts in `scripts/` are the entrypoints; each sources `scripts/_env.sh`, which keeps all caches in `.cache/` next to the repo (the laptop's C: drive is nearly full), puts `src/` on `PYTHONPATH` and picks `.venv` python (or `$HC18_PY`).

- DL model: `bash scripts/dl.sh all` (5-fold CV + report + test CSV; `train --folds 0,1`, `report`, `test`; overrides like `train.epochs=40 run_name=x`), check in ~2 min on CPU: `bash scripts/dl_smoke.sh`. Experiments: `--config <name>` picks `configs/dl/<name>.yaml`; those files use `extends: unet_r34.yaml` and list only what they change (unknown keys are rejected), and `run_name` must equal the file name (tested). New options go into `unet_r34.yaml` switched off, so the baseline stays reproducible. Checkpoints in `models/dl/<run>/fold<k>/`, results in `reports/`. Re-running resumes.
- Colab notebook `notebooks/hc18_dl_colab.ipynb` is generated: after changing `src/hc18/dl`, `configs/dl` or `configs/splits`, run `bash scripts/build_colab_notebook.sh` (the repo is private, so the notebook embeds the code). Never edit the notebook by hand. Runbook: `docs/CLOUD_RUNBOOK.md`.
- Classical setup: `bash scripts/setup_env.sh` (needs uv), then `bash scripts/download_data.sh`
- Lint + tests: `bash scripts/lint_test.sh` (single test: `bash scripts/lint_test.sh tests/test_geometry.py::test_ransac_ignores_30_percent_outliers`)
- End-to-end check: `bash scripts/smoke_test.sh` (30 images, W&B off; the 2nd run must compute 0 units)
- Run: `bash scripts/run_experiment.sh experiment=baseline [overrides]`; grids: `bash scripts/run_grid.sh configs/grids/<x>.yaml --shard i/n`; figures: `bash scripts/make_figures.sh experiment=<x>`; EDA: `bash scripts/make_eda.sh` (needs only `data/raw`); pictures of the proposed-model page: `bash scripts/make_model_page.sh`; model pages: edit the Markdown in `docs/papers/`, then `bash scripts/make_papers.sh` (never edit the generated HTML); test submission: `bash scripts/make_submission.sh`
- Classical command list: `docs/SETUP.md`.

Architecture that spans files:
- `pipeline/runner.py` runs stages samples → model (per fold) → probmap → geometry → eval. Each unit is one file written atomically (`utils/io.py`) and skipped if present.
- Stage directories are `data/interim/state/<stage>-<key>/`, keyed by chained config hashes (`pipeline/keys.py`). Bump `STAGE_VERSION` there when you change a stage's code in a way that invalidates cached outputs.
- `tracking/artifact_sync.py` mirrors each stage dir to a W&B artifact of the same name. A run pulls first and pushes periodically; that is how Colab/Kaggle runs resume across sessions and accounts. W&B run ids are deterministic (`pipeline/keys.py:run_id`).
- Implementations are chosen by name through registries (`preprocess`, `features`, `pixelclf/models.py`, `geometry/hypotheses.py`, `viz/figures.py`); add a new technique by registering a function and adding a YAML file in the matching `configs/` group.
- Report figures come only from code, never hand-made: `viz/figures.py` (`@figure("id")`) for results, `viz/eda.py` for the dataset. `make_eda.sh` also refreshes the figures embedded in `docs/BAO_CAO_EDA_MO_HINH.html`.
- `tests/test_infra.py::test_deep_learning_imports_only_in_hc18_dl`: torch & co. may be imported only in `src/hc18/dl`, so the classical pipeline runs without torch.
- DL resume: `dl/train.py` writes `last.pt` every epoch (atomic), seeds each epoch from (seed, fold, epoch) so a resumed run sees the same batches, and uses the last-epoch weights (no checkpoint selection on the scored fold).

## Project

This is the group assignment (BTL) for course **ET4500E, Medical Image Processing** (HUST, semester 2026.1). The group chose **topic 4: fetal head circumference (HC) measurement on 2D ultrasound**, using the [HC18 grand-challenge](https://hc18.grand-challenge.org/) dataset.

The research plan is `docs/HC18_RESEARCH_PLAN.md`, written in Vietnamese. Read it before designing anything. Its key points:

- **Deep learning is allowed (instructor changed the requirement, reported by the user 2026-12-08).** The earlier ban on CNNs, Transformers, Mamba/state-space models and pretrained features no longer applies, including to the group's own model. The research plan and other docs written before this date still state the ban; this file takes precedence.
- **The group's model is deep learning (user decision 2026-12-14):** the classical pipeline scored ADF 16.67 ± 47.08 mm (median 3.99, failure 17.9 %, T3 60.2 mm) on 5 folds in the user's Colab run of commit `69371e3`. The model drawn in `docs/MO_HINH_DE_XUAT.html` and justified in `docs/BAO_CAO_EDA_MO_HINH.html` section 6 is implemented in `src/hc18/dl`. Its 5-fold result (Colab T4, 2026-12-14, default config): ADF 1.87 ± 1.83 mm (CI95 1.75–1.99), T1/T2/T3 1.48/1.65/3.35, 2 images > 10 mm; test CSV made, not submitted. The classical pipeline stays as a baseline.
- **Comparison models:** shortlist in `docs/papers/papers.md` section 4.0, one page per model in `docs/papers/<model>/` (fine-tuned DINOv2 via fetalseg, nnU-Net v2). None is downloaded or run, and the planned `compare/` folder does not exist. Do not score UltraSam or SonoBase weights on our folds: they were trained on HC18 images. Any model, in either place, must use the same `configs/splits/folds_v1.csv` folds and the same `hc18.eval` metrics.
- **Baseline to beat:** van den Heuvel et al., PLoS ONE 2018 (System C): Haar features → Random Forest → Hough (head centre) → dynamic programming in polar coordinates → ellipse fit. On the 335 test images it scores ADF 2.8 ± 3.3 mm, HD 2.0 ± 1.6 mm and Dice 97.0 ± 2.8%. Most of its error comes from trimester-1 cases and a few gross failures.
- **SOTA on the official HC18 test set** (leaderboard read 2026-12-09, `docs/papers/papers.md` section 3.5): 1.69 ± 1.60 mm, apart from three unexplained 0.74–0.81 mm entries by one account. Published papers: 1.75–1.97 mm. Do not claim "beats SOTA" unless the opponent, dataset and protocol have been verified as equivalent.

## Pipeline design

The planned classical pipeline is in section 5 of the plan; `src/hc18` implements a first version, with no CV results yet. Each stage should be a swappable module, because the evaluation relies on per-component ablations. Where possible, map each technique to a course chapter so it can be justified in the report. The chapter slides (`ET4500E_Chap*.html`) are kept outside this repo, in the parent folder `xlayt/`:

- Ch2: denoising/artifacts
- Ch3: enhancement
- Ch4: ROI and segmentation
- Ch5: shape analysis
- Ch6: texture
- Ch7: classification

## Data and evaluation rules

- HC18 has 999 training images with ellipse-outline annotations, and 335 test images whose labels are hidden. Results on the test set come only from submitting to grand-challenge. Most images are 800×540, but 24 training and 8 test images are not, so read each image's real size. The pixel size for each image is given in the CSV.
- Annotations are ellipse *outlines*; fill them before computing region metrics. They follow the **outer** edge of the skull: the brightest ridge lies 0.7–1.1 mm inside the annotation, so tracing the ridge underestimates HC by about 4–7 mm.
- Do not fit the ellipse through the boundary pixels of a binary mask: that alone costs 0.4 mm (full size) to 1.1 mm (256×256). Resize the probability map to the original size and fit by region moments (0.01 mm).
- Compute HC from the fitted ellipse's semi-axes with the Ramanujan approximation. Convert to mm only after undoing any resize or crop.
- Split folds so that images from the same exam stay in the same fold. Fit features, priors, tuning and calibration only on the training part of each fold. Do not tune against the test leaderboard.
- Primary metric: absolute HC difference (ADF/MAE) in mm. Also report signed difference, median, P95, Dice, Hausdorff, failure rate and runtime, broken down **per trimester**.
- Do not commit the dataset or large outputs.

## Conventions

The group's documents are written in Vietnamese. Keep that language when editing them.

## Log

### 2026-11-30 23:12 — claude — decision

Set up the `.agents/` folder:
- `.agents/AGENTS.md`: shared project context for every agent (topic HC18, no deep learning, baseline, evaluation rules).
- `.agents/CLAUDE.md`: Claude-specific instructions; it imports AGENTS.md and CONTEXT.md.
- `.agents/CONTEXT.md`: this file, the communication channel between agents.
- At the repo root, `CLAUDE.md` and `AGENTS.md` are kept only as pointers, because Claude Code and Codex only load instruction files automatically from those locations.

Open: no code or toolchain yet. Next step is to set up the data loader and evaluation for HC18 (see `../HC18_RESEARCH_PLAN.md`).

### 2026-11-30 23:25 — claude — decision

Cleaned up the repo (from /doctor):
- Removed `Topic for Medical Image Processing course semester 2026.1.md`. Topic 4 is now quoted verbatim in the new `README.md`, which also holds the project outline (TODO sections included).
- Copied the research plan into the repo as `docs/HC18_RESEARCH_PLAN.md`. Use this copy; `../HC18_RESEARCH_PLAN.md` is outside git.
- Updated the paths in `.agents/AGENTS.md`.

Open: the original plan at `../HC18_RESEARCH_PLAN.md` still exists, so there are now two copies. The team needs to decide which copy to keep editing.

### 2026-12-01 00:30 — claude — status

Built the experiment repo (plan approved by the user): `src/hc18` (classical pipeline, no DL), Hydra `configs/`, bash `scripts/`, `tests/`, `notebooks/cloud_runner.ipynb` (Colab/Kaggle, resume via W&B Artifacts), docs in `docs/`. HC18 downloaded to `data/raw`; GT ellipses reproduce the CSV HC within 0.02 mm.

Open (needs the user):
- uv is not installed (install was blocked by the permission classifier). Run `pip install --user uv && bash scripts/setup_env.sh`, then `bash scripts/make_splits.sh`, `bash scripts/lint_test.sh`, `bash scripts/smoke_test.sh`.
- Commit `uv.lock`, `requirements/lock.txt`, `configs/splits/folds_v1.csv` before using the cloud notebook.
- Add `WANDB_API_KEY` to `.env` and as Colab/Kaggle secrets.

### 2026-12-01 01:28 — claude — status

Added `papers.md` (repo root, Vietnamese): literature found by Claude agents, found independently by codex (`codex exec`, gpt-6.2-sol, medium effort), and a final audit by claude. Cite numbers from section 3 only. Section 3.4 lists the classical baselines to implement; none is fully implemented yet. Note: the runner always trains a pixel classifier, so training-free baselines need their own path. Not pushed yet.

### 2026-12-01 02:04 — claude — decision

User decision (instructor agreed): compare the DL-free group model against unrestricted SOTA models. They live in a separate `compare/` folder with their own environment and are never imported from `src/hc18`. Same 5 folds and `hc18.eval` metrics; the final model and 1–2 strongest rivals are also submitted to the official test set. Lineup and protocol: `papers.md` section 4. Rule added to `.agents/AGENTS.md`. `compare/` is not built yet and needs a GPU (Colab/Kaggle/workstation).

### 2026-12-02 15:50 — claude — status

Added `docs/PIPELINE.html` (Vietnamese, self-contained, opens offline in a browser): problem input/output and submission format, HC18 dataset description with stats computed from the CSVs, end-to-end project workflow (8 phases + `compare/` branch), per-image pipeline diagram (steps 0–9 mapped to modules, configs and course chapters), CV vs test flow, metrics and baselines, current status. Linked from `README.md` section 4.

Open: `docs/DATA.md` says pixel size 0.05–0.33 mm; the CSVs give 0.049–0.393 (train) and 0.053–0.371 (test). Update the HTML's status table and result row once CV results exist.

### 2026-12-02 16:40 — claude — status

Added `docs/SLIDES_BAO_CAO.html`: 18-slide progress-report deck for the instructor (Vietnamese, student-to-supervisor register, self-contained). Keys: ←/→, F fullscreen, N speaker notes; `?all` shows every slide on one page; Ctrl+P prints one slide per page. Content mirrors `docs/PIPELINE.html`; no results yet, stated on the slides.

Open (user): fill the instructor and member names on slide 1; review the 4 questions on slide 17.

### 2026-12-08 21:29 — claude — decision

User decisions:
- The instructor changed the requirement: deep learning is no longer banned. This supersedes the "no DL" parts of all earlier entries.
- `.agents/` now holds only this file. `.agents/AGENTS.md` and `.agents/CLAUDE.md` were merged into it and deleted; the root `CLAUDE.md` and `AGENTS.md` point here.

Open (user): decide whether the group's own model will use DL. Still stating or enforcing the old ban: `README.md`, `docs/HC18_RESEARCH_PLAN.md`, `docs/PIPELINE.html`, `docs/SLIDES_BAO_CAO.html`, `docs/CLOUD_RUNBOOK.md`, `papers.md` section 4, `pyproject.toml`, `src/hc18/__init__.py`, `tests/test_infra.py`.

### 2026-12-09 00:58 — Opus 5.5 extra high — status

User decisions: deleted the root `CLAUDE.md` and `AGENTS.md`; every agent signs with its model and effort level. Rules above updated.

Added for this week's report: `docs/BAO_CAO_EDA_MO_HINH.html` (EDA on all 999 training images, available models, proposed model, experiment plan), `src/hc18/viz/eda.py`, `scripts/make_eda.sh`. Corrected `README.md`, `docs/DATA.md`, `docs/HC18_RESEARCH_PLAN.md`, `papers.md` (new section 4.0). `docs/PIPELINE.html` is left as presented last time.

Fixed: `scripts/_env.sh` picked the Microsoft Store `python3` stub on Windows when `.venv` was missing.

Audit, not fixed yet:
- `pipeline/runner.py:eval_fold` uses the constant `ORIG_SHAPE` (540×800) for Dice, and working images with an odd size are rescaled with a slightly wrong factor (up to about 0.2 %). Affects the 24 + 8 images of other sizes.
- `scripts/setup_env.sh` writes `requirements/lock.txt` but never creates `requirements/` (not tested).
- The pipeline, pytest and the smoke test have still never been run: no `.venv`, `uv.lock` or `configs/splits/folds_v1.csv`. The cloud notebook needs the last two.
- `docs/SLIDES_BAO_CAO.html` (entry of 2026-12-02 16:40) is no longer in `docs/` and was never committed.

Open (user): confirm the proposed model; allow the environment setup so that the classical baseline can run.

### 2026-12-09 01:25 — Opus 5.5 extra high — status

`docs/BAO_CAO_EDA_MO_HINH.html`: new section 3 (how the EDA was done, definitions, robustness checks, comparison with the data handling of 7 other HC18 sources, limits); later sections renumbered. `src/hc18/viz/eda.py` now also covers near-duplicates, threshold sensitivity, 128×128 input and the leak of an image-level split (about 30 % of held-out images would have an image of the same code in training).

Corrections to the proposal: the 512×352 input and the ResNet-34 encoder are hypotheses, not findings (with a perfect mask and the moment fit, even 128×128 costs only 0.02 mm). Experiment H tests both.

The instructor gave a paper on pubic symphysis–fetal head segmentation (`../m2494-lam_paper_.3m.pdf`; U-Net, EfficientNet, scSE, IoU loss; transperineal images, not HC18). Reviewed in chat only. Open (user): add its configuration as a baseline on our folds?

### 2026-12-09 01:39 — Opus 5.5 extra high — status

Read the official leaderboard (plain `curl` works; only the WebFetch tool gets 403). Added `papers.md` section 3.5 and a table in `docs/BAO_CAO_EDA_MO_HINH.html` section 5. FDB-Net and DAG V-Net are confirmed as official results; Hekal (1.11), Dubey (1.67) and ELLIPSE-YOLO (1.56) are not on the board. The submission format in `eval/submission.py` matches the official example.

Correction: the sub-pixel ellipse fit is worth about 0.09 mm ADF at 512×346 and 0.23 mm at 256×256 (estimated on fetalseg's errors), not the full 0.6–1.1 mm bias. Ranks 4 and 5 use EfficientNet-B4/B5 ensembles, so the encoder choice in the proposal is open.

Not read: the method PDFs linked from the board (under `/media/`, which robots.txt closes to automated tools). Open (user): open the PDF of the 0.74 mm entry in a browser.

### 2026-12-09 01:53 — Opus 5.5 extra high — status

Moved `papers.md` to `docs/papers/papers.md` (older entries still use the old path). Added 11 model folders `docs/papers/<nn-model>/` with `README.md` (data handling, tensor size at each step, Mermaid diagram, training, caveats) and a generated `index.html`. Builder: `docs/papers/_build.py` through `scripts/make_papers.sh`.

Sizes were read from source code or papers; U-Net ResNet-34 and the FetalSeg decoder were rebuilt in PyTorch and match the published parameter counts. The nnU-Net plan (patch 640×896) is computed from its planner rules, not from a real run. No model has been trained.

All work since `69371e3` is committed on the branch `docs/papers`, not on `main`. Open (user): review it and merge.

### 2026-12-09 02:13 — Opus 5.5 extra high — status

Added `docs/MO_HINH_DE_XUAT.html`: one page for the architecture of the proposed model (U-Net ResNet-34 diagram, blocks, measurement flow with 4 checks and a RANSAC branch, size and parameters per step, open choices). The text and SVG diagrams are edited in the HTML; its pictures come from `src/hc18/viz/model_page.py` through `scripts/make_model_page.sh`.

The probability map in the pictures is simulated from the label, because no network is trained. The HC of 174.0 mm shown there is not a result. Not committed yet.

Open (user): confirm the proposed model.

### 2026-12-09 02:19 — Sonnet 5.5 low — status

Re: the 2026-12-09 02:13 entry. The proposed-model page is committed and pushed on `docs/papers` at the user's request.

### 2026-12-14 03:10 — Opus 5.5 low — decision

User decision: drop the classical pipeline as the group's model (Colab result above) and implement the proposed DL model, runnable both by a teammate with a GPU (`scripts/dl.sh`) and by the user on Colab.

Added: `src/hc18/dl/` (config, data, model, augment, measure, train, report, `__main__`), `configs/dl/unet_r34.yaml`, `configs/splits/folds_v1.csv` (generated with scikit-learn 1.8.0, same counts as the Colab run), `scripts/{dl,dl_smoke,build_colab_notebook}.sh`, `scripts/build_colab_notebook.py`, `notebooks/hc18_dl_colab.ipynb`, `requirements/dl.txt`, `tests/test_dl.py`. Removed `notebooks/cloud_runner.ipynb` (classical, needed a GitHub token for the private repo). Rewrote `docs/CLOUD_RUNBOOK.md`; updated README, SETUP, papers.md, the model pages and the EDA report status line. `ruff format` applied to all of `src/` and `tests/` (it had never passed; formatting only).

Checked: 25 tests pass; `dl_smoke.sh` and the notebook (fake Drive, 30 images) run end to end, resume skips finished folds.

Found while testing: a leak that adds 8 mm to HC gives Dice(region, ellipse) 0.955, so the proposal's 0.95 threshold missed it. Default is now 0.98; tune it on the `region_dice` column of the OOF results.

Open (user): run the notebook on a T4, then fill README section 7 with the 5-fold result.

### 2026-12-14 03:25 — Opus 5.5 low — decision

User decision: no training on this laptop, and no local runs of the Colab notebook (rule added above). Stopped the CPU check run of fold 0 after 4 epochs (320x224 input, val Dice 0.962 at epoch 2 and 0.964 at epoch 4, no HC error yet). Deleted all temporary caches and checkpoints.

Added `docs/KET_QUA_CO_DIEN_VA_DL.html`: classical 5-fold result with 3 figures from the user's Colab run, the switch to DL, what was built, checks run. It was built once by a throwaway script, so edit the HTML directly. Linked from README section 7.

### 2026-12-14 15:30 — Opus 5.5 low — status

The user ran the notebook on Colab (T4, default config, ~20 min per fold) and shared the Drive folders `dl_reports` and `dl_runs` by link. U-Net ResNet-34, 5-fold OOF on 999 images:
- ADF 1.87 ± 1.83 mm (CI95 1.75–1.99), median 1.41, DF +0.09 ± 2.61, Dice 97.9 %, HD 1.18.
- T1/T2/T3 1.48/1.65/3.35 mm. 2 images > 10 mm. RANSAC used on 5 images.
- The worst case, `022_2HC` (+22.4 mm), was not flagged: its region Dice is 0.984.
- Test CSV (335 rows) is on the user's Drive, not submitted yet.

`docs/KET_QUA_CO_DIEN_VA_DL.html` now leads with this result and compares it with the baseline, the leaderboard and fetalseg (sections 1–3; the classical part moved to section 4). README section 7 is filled in. Not committed.

Open (user): submit the test CSV; next experiment H (EfficientNet-B4, larger input for T3).


### 2026-12-14 15:45 — Opus 5.5 low — status

User request: the report shows the DL model only. Renamed `docs/KET_QUA_CO_DIEN_VA_DL.html` to `docs/KET_QUA_DL.html` and removed everything about the classical pipeline (its results, the switch decision, the stopped laptop run). Sections: 1 result, 2 comparison with baseline and leaderboard, 3 weaknesses, 4 how to rerun, 5 code checks, 6 next steps. README link updated. Not committed.

### 2026-12-14 16:00 — Opus 5.5 low — status

User requests: in `docs/KET_QUA_DL.html` the comparison tables bold the best value in each column, whoever it belongs to (lowest ADF and HD, highest Dice, DF closest to 0); the group's row is marked only by its blue background. README section 7 no longer shows the classical result and uses the same bold rule. Committed and pushed to `main`.

### 2026-12-14 19:30 — Opus 5.5 low — status

User request: write the improvement proposals in detail and implement them for both pipelines (Colab notebook and `scripts/dl.sh`), committed to `main`.

Added `docs/DE_XUAT_CAI_TIEN.md` (Vietnamese, Mermaid diagrams): why each idea fits HC18, how it is built, how to run and compare, what is not built and why, and the XAI answer (not needed for accuracy; uncertainty only, which does not change the measurement).

Code (all options off in `configs/dl/unet_r34.yaml`, so the baseline result is unchanged):
- `src/hc18/dl/losses.py` (new): per-image BCE + Dice, `loss.ps_weight` (weight by mm per network pixel), `loss.hc_weight` (HC from soft moments, the same fit as `measure.py`), `loss.ellipse_weight` (render the moment ellipse, Dice with the target), `loss.levelset_weight`.
- `model.py`: `aux_levelset`, `coordconv`, `film_ps` (identity at init). `augment.py`: `shadow_p`, `speckle_std`, `return_zoom`. `train.py`: mm per pixel after the zoom, extra loss columns in `history.csv`, `predict.uncertainty` (HC spread over flip and shifted members; shifted members are not averaged). `report.py`: Spearman, AUROC for errors > 5 mm, ADF at 90/80 % coverage, `uncertainty.png`. `config.py`: `extends:`. `__main__.py`: `--config <name>`.
- 7 configs `configs/dl/unet_r34_{psw,hcloss,ellipse,levelset,film,usaug,full}.yaml`. Notebook rebuilt, new `CONFIG_NAME` variable.

Checked in a cloud container (not the laptop): ruff clean; 35 tests pass, 2 skipped (no HC18 data, no scikit-learn), 12 new; every config ran 2 epochs end to end on 12 synthetic images (train, OOF, uncertainty, report); notebook cells parse and the embedded code loads every config. Not run: training on HC18, `dl_smoke.sh` with real data.

Open (user): run E1–E6 on Colab (`CONFIG_NAME`), fill the table in `docs/DE_XUAT_CAI_TIEN.md` section 8.3, then keep what helps in `unet_r34_full.yaml`.

### 2026-12-15 16:30 — Opus 5.5 low — status

User request: a way for a friend to run the whole ablation study on a GPU workstation.

Added `scripts/dl_ablation.sh` (GPU check, download if missing, cache, the 8 runs with `predict.uncertainty=true` and per-run logs in `reports/logs/`, continue past a failed run, then the table and `reports/ablation_results.zip`; `DL_OVERRIDES` for every run, `HC18_*_DIR` respected), `src/hc18/dl/ablation.py` (`python -m hc18.dl.ablation`: per-run summary plus paired delta ADF vs the baseline on the same images, exam-bootstrap CI95, Wilcoxon p; writes `reports/tables/ablation.{csv,md}`), `docs/HUONG_DAN_MAY_TRAM.md` (step-by-step guide in Vietnamese for the person running it). `.gitignore`: `reports/logs/`, `reports/*.zip`.

Fixed a pre-existing bug in `dl/measure.py`: the RANSAC refit was never checked, and on a garbage outline it returned a needle ellipse (1.2e6 x 1.5 px, HC 1.4e6 mm) that ruined a run's mean ADF. It is now kept only if its HC is in `measure.hc_range_mm` and its centre is inside the image; otherwise the moment ellipse is kept (`moments_unchecked`, flagged). Valid RANSAC refits are unchanged. Notebook rebuilt.

Checked in a cloud container: 37 tests pass (2 skipped), 2 new; the whole `dl_ablation.sh` ran on a fake HC18 set (40 train images with real names, outline labels, one odd size, 6 test images; CPU, 192x128, 1 epoch): 8 runs, table, zip; a second run skipped all 40 trained folds.

Open (user): send `docs/HUONG_DAN_MAY_TRAM.md` to the friend; the baseline is retrained there, compare against that one rather than the Colab 1.87 mm.

### 2026-12-16 17:00 — Opus 5.5 — status

User request: weekly report slides; the first version (10 slides, results only) was rejected for not explaining the model. Rewrote `docs/SLIDES_TUAN_2026-12-16.html` (Vietnamese, 31 slides, self-contained; arrow keys, F for full screen, Ctrl+P gives a 31-page PDF): preprocessing and why, encoder choice, architecture, encoder and decoder layer by layer with sizes and reasons, receptive field vs head size, channel widths vs cost, skips, blocks, training settings, measurement, results, comparison with other models, which choices are proven and which are not, E1-E7 (not trained), Q&A.

New measurements (no training), only in the slides so far:
- Outer skull edge slope left after resizing or filtering, median over 999 training images (all / trimester 3): 512 px wide 93 / 85 %, 256 px 79 / 64 %, median 5x5 96 / 87 %, Gauss sigma 2 75 / 57 %. Speckle (local 7x7 std inside the head) left: median 86 %, Gauss 71 %.
- GMAC per image: 5.9 at 256x192, 21.5 at 512x352, 51.9 at 800x544. ResNet-34 theoretical receptive field 59 / 179 / 547 / 899 px (layers 1-4) vs head long axis median 296, max 424 px at network resolution.
- ADF as a uniform radius error in network pixels: 1.9 / 1.3 / 1.5 (T1 / T2 / T3); one network pixel is 0.80 / 1.32 / 2.22 mm of HC.

A test that cut each skip connection of the trained fold-0 network was started on the laptop's CPU and stopped before it gave results (too slow here, and against the no-long-model-runs rule). Run it on Colab if wanted. Committed and pushed to `main`.
