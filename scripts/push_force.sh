#!/usr/bin/env bash
# Commit everything and FORCE-push to origin/main, after safety checks.
#   bash scripts/push_force.sh ["commit message"]
# Refuses to push if a secret-looking file or value, or a file > 20 MB, is staged.
# Force push overwrites whatever is on GitHub: teammates must pull before they push.
set -euo pipefail
cd "$(dirname "$0")/.."
msg="${1:-Sync local project}"

git branch -M main
git add -A

fail() { echo "BLOCKED: $1" >&2; git reset -q; exit 1; }

# 1. Files that must never be committed.
bad_files=$(git diff --cached --name-only --diff-filter=AM | grep -E \
  '(^|/)\.env(\..+)?$|\.pem$|\.key$|\.p12$|(^|/)kaggle\.json$|credentials.*\.json$|service_account.*\.json$|settings\.local\.json$|(^|/)CLAUDE\.local\.md$|^data/|^\.cache/|(^|/)wandb/' \
  | grep -v '\.env\.example$' || true)
[ -z "$bad_files" ] || fail "sensitive/generated files staged:
$bad_files"

# 2. Secret-looking values in added lines.
secrets=$(git diff --cached -U0 --diff-filter=AM | grep -E '^\+' | grep -nE \
  '(ghp_|gho_|ghs_|github_pat_)[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|(WANDB_API_KEY|GH_TOKEN|KAGGLE_KEY)[[:space:]]*=[[:space:]]*["'"'"']?[A-Za-z0-9_-]{8,}' \
  || true)
[ -z "$secrets" ] || fail "secret-looking values in staged changes:
$secrets"

# 3. Large files (GitHub rejects > 100 MB; data belongs on Zenodo / W&B, not git).
while IFS= read -r f; do
  [ -f "$f" ] || continue
  size=$(wc -c <"$f")
  [ "$size" -le 20000000 ] || fail "$f is $((size / 1000000)) MB"
done < <(git diff --cached --name-only --diff-filter=AM)

git commit -m "$msg" || echo "(nothing new to commit)"
git push -u origin main --force
