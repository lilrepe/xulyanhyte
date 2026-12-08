#!/usr/bin/env bash
# Rebuild docs/papers/papers.html and docs/papers/<model>/index.html from their Markdown files.
# Needs Chrome or Edge, and internet (marked and mermaid come from a CDN).
#   bash scripts/make_papers.sh [model folder ...]
source "$(dirname "$0")/_env.sh"
"$PY" docs/papers/_build.py "$@"
