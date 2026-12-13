#!/usr/bin/env bash
# Create .venv (Python 3.12) with the locked dependencies, using uv.
#   bash scripts/setup_env.sh          # laptop / workstation
# Cloud notebooks do not use this: they run `pip install -r requirements/lock.txt`.
source "$(dirname "$0")/_env.sh"

if command -v uv >/dev/null 2>&1; then UV=(uv)
elif python -m uv --version >/dev/null 2>&1; then UV=(python -m uv)
else
  echo "uv not found. Install it once (no admin rights needed), then rerun:" >&2
  echo "  pip install --user uv      or see https://docs.astral.sh/uv/" >&2
  exit 1
fi

"${UV[@]}" python install 3.12
[ -f uv.lock ] || "${UV[@]}" lock
"${UV[@]}" sync --locked
mkdir -p requirements
# Plain-pip lock file for Colab / Kaggle / people without uv.
"${UV[@]}" export --locked --no-hashes --no-dev --no-emit-project --format requirements-txt \
  -o requirements/lock.txt >/dev/null
echo "OK: $("$HC18_ROOT/.venv/"*/python* -c 'import sys; print(sys.version.split()[0])' 2>/dev/null || true) in .venv"
