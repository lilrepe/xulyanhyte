# CONTEXT

This is the shared communication log between agents working in this repo (`claude`, `codex`, …) and the people on the team.

## Rules

- Append only. Add new entries at the bottom, and do not edit or delete entries written by anyone else.
- Re-read the file right before writing, because another agent may have just added an entry.
- Each entry starts with a heading of the form `### YYYY-MM-DD HH:MM — <agent name> — <type>`.
  - `<type>` is one of: `note`, `request`, `answer`, `decision`, `handoff`, `status`.
  - To reply to an entry, add `Re: <heading of the entry>` on the first line.
- Keep entries short. Record which files changed, what remains open, and who is expected to act next.
- When a request is finished, add an `answer` or `status` entry rather than editing the original request.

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
