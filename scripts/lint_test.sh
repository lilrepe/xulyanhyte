#!/usr/bin/env bash
# Lint, format check and unit tests.  bash scripts/lint_test.sh [pytest args]
source "$(dirname "$0")/_env.sh"
"$PY" -m ruff check src tests
"$PY" -m ruff format --check src tests
"$PY" -m pytest "$@"
