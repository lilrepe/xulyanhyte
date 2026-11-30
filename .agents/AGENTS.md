# AGENTS.md

Shared instructions for coding agents (Claude Code, Codex, Gemini CLI, ...) working in this repository. All paths below are relative to the repository root (`btl/`), not to this folder.

## Agent coordination

Several agents (for example `claude` and `codex`) work in this repo. They coordinate through `.agents/CONTEXT.md`:

- Read `.agents/CONTEXT.md` before you start a task. Read it again right before you write to it, because another agent may have added entries since.
- Write only by appending a new entry at the bottom, using the format given in that file. Sign each entry with your agent name: `claude`, `codex`, and so on.
- Never edit or delete another agent's entry. To answer a request or close it, add a new entry that references the earlier one by its heading.
- Put durable project rules in this file. CONTEXT.md is for handoffs, requests, decisions and status updates.

## Current state

There is no code, toolchain or dataset yet. The repo holds only the course topic list: `Topic for Medical Image Processing course semester 2026.1.md`. No build, lint or test commands exist. Do not invent any. When you add a toolchain, record its commands in `README.md` and here. `../AGENTS.md` contains the workspace-wide conventions.

## Project

This is the group assignment (BTL) for course **ET4500E, Medical Image Processing** (HUST, semester 2026.1). The group chose **topic 4: fetal head circumference (HC) measurement on 2D ultrasound**, using the [HC18 grand-challenge](https://hc18.grand-challenge.org/) dataset.

The research plan lives outside this repo at `../HC18_RESEARCH_PLAN.md`, written in Vietnamese. Read it before designing anything. Its key points:

- **Hard constraint from the instructor:** no deep learning. That rules out CNNs, Transformers and Mamba/state-space models, and also features taken from pretrained networks. Allowed: classical image processing, classical ML (Random Forest, Extra Trees, LightGBM, CatBoost) and geometric optimization. The instructor's goal is that every step can be explained.
- **Baseline to beat:** van den Heuvel et al., PLoS ONE 2018 (System C): Haar features → Random Forest → Hough (head centre) → dynamic programming in polar coordinates → ellipse fit. On the 335 test images it scores ADF 2.8 ± 3.3 mm, HD 2.0 ± 1.6 mm and Dice 97.0 ± 2.8%. Most of its error comes from trimester-1 cases and a few gross failures.
- **Deep-learning SOTA on HC18:** about 1.75–1.97 mm MAE. Do not claim "beats SOTA" unless the opponent, dataset and protocol have been verified as equivalent.

## Planned pipeline (not implemented yet)

```
image + mm/pixel → denoise/normalize → multi-scale hand-crafted features
→ classical classifier: skull/edge probability map
→ multiple centre/ellipse hypotheses → closed-contour DP in polar coords
→ RANSAC + robust ellipse fit → candidate scoring/selection
→ HC (mm) + ellipse + confidence score
```

Each stage should be a swappable module, because the evaluation relies on per-component ablations. Where possible, map each technique to a course chapter so it can be justified in the report. The chapter slides are in `../ET4500E_Chap*.html`:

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
