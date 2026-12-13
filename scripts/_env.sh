#!/usr/bin/env bash
# Sourced by every script: repo root, .env, caches on the repo's drive, python to use.
# Works in Git Bash (Windows), Linux, Colab and Kaggle.
set -euo pipefail

_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if command -v cygpath >/dev/null 2>&1; then _root="$(cygpath -m "$_root")"; fi # Git Bash -> D:/...
export HC18_ROOT="${HC18_ROOT:-$_root}"
cd "$HC18_ROOT"

# Secrets / personal settings (gitignored). See .env.example.
if [ -f .env ]; then set -a; . ./.env; set +a; fi

# Keep every cache next to the repo (on D: on the laptop, C: has little free space).
export HC18_CACHE_DIR="${HC18_CACHE_DIR:-$HC18_ROOT/.cache}"
mkdir -p "$HC18_CACHE_DIR/tmp"
export WANDB_DIR="${WANDB_DIR:-$HC18_CACHE_DIR/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$HC18_CACHE_DIR/wandb-cache}"
export WANDB_DATA_DIR="${WANDB_DATA_DIR:-$HC18_CACHE_DIR/wandb-data}"
export WANDB_ARTIFACT_DIR="${WANDB_ARTIFACT_DIR:-$HC18_CACHE_DIR/wandb-artifacts}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HC18_CACHE_DIR/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$HC18_CACHE_DIR/uv-python}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HC18_CACHE_DIR/pip}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$HC18_CACHE_DIR/matplotlib}"
export JOBLIB_TEMP_FOLDER="$HC18_CACHE_DIR/tmp"
export TMPDIR="$HC18_CACHE_DIR/tmp" TMP="$HC18_CACHE_DIR/tmp" TEMP="$HC18_CACHE_DIR/tmp"
export PYTHONUTF8=1
export TORCH_HOME="${TORCH_HOME:-$HC18_CACHE_DIR/torch}" # ImageNet weights (~85 MB)
# Import hc18 from src/ without installing the package (Windows python wants ";").
_sep=":"; if command -v cygpath >/dev/null 2>&1; then _sep=";"; fi
export PYTHONPATH="$HC18_ROOT/src${PYTHONPATH:+$_sep$PYTHONPATH}"
mkdir -p "$WANDB_DIR"

# Python: $HC18_PY > project venv (uv) > system python (cloud notebooks install into it).
if [ -n "${HC18_PY:-}" ]; then PY="$HC18_PY"
elif [ -x .venv/Scripts/python.exe ]; then PY="$HC18_ROOT/.venv/Scripts/python.exe"
elif [ -x .venv/bin/python ]; then PY="$HC18_ROOT/.venv/bin/python"
else # run it: on Windows `python3` can be a Microsoft Store stub that exists but does not work
  for PY in python3 python; do "$PY" -c "" >/dev/null 2>&1 && break; done
  PY="$(command -v "$PY")"
fi
export PY

STATE_DIR="${HC18_STATE_DIR:-data/interim/state}"
export STATE_DIR
