#!/usr/bin/env bash
# Unattended final run on the pod, then publish results to GitHub.
# Usage: bash anticipate/run_all.sh HTTPS_REPO RESULTS_BRANCH RUN_DIR MAX_HOURS VARIANT
# Needs: vLLM serving on MODEL_URL (default http://127.0.0.1:8000/v1), git user.name/email,
# and GITHUB_TOKEN in the environment for the push. Never terminates the pod itself.
set +x
set -euo pipefail
trap '' HUP

publish_tree=
finish() {
  local status=$?
  trap - EXIT
  if [[ -n $publish_tree ]]; then git worktree remove --force "$publish_tree" || true; fi
  printf 'STOP THE POD MANUALLY\n'
  exit "$status"
}
trap finish EXIT
fail() { printf '%s\n' "$1" >&2; exit 2; }

(( $# == 5 )) || fail "Usage: $0 HTTPS_REPO RESULTS_BRANCH RUN_DIR MAX_HOURS VARIANT"
remote=$1; branch=$2; run_dir=$3; hours=$4; variant=$5
[[ $remote =~ ^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/?$ ]] || fail "Use an HTTPS GitHub repository URL"
[[ $hours =~ ^[0-9]+([.][0-9]+)?$ ]] || fail "MAX_HOURS must be a number"
[[ $variant =~ ^[ABC]$ ]] || fail "VARIANT must be A, B or C"
[[ $run_dir == /* ]] || fail "RUN_DIR must be an absolute persistent path"
mkdir -p -- "$run_dir"
root=$(git rev-parse --show-toplevel)
cd "$root"
git diff-index --quiet HEAD -- || fail "Use a clean, committed experiment checkout"
git check-ref-format "refs/heads/$branch"
git_name=$(git config --get user.name) && [[ -n $git_name ]] || fail "Set git user.name"
git_email=$(git config --get user.email) && [[ -n $git_email ]] || fail "Set git user.email"
[[ -n ${GITHUB_TOKEN:-} ]] || fail "Export GITHUB_TOKEN first (read -s)"
exec 9>"$run_dir/.run.lock"
flock -n 9 || fail "RUN_DIR already has an active worker"
revision=$(git rev-parse HEAD)
printf '%s\n' "$revision" > "$run_dir/source-commit.txt"
printf 'variant=%s max_hours=%s\n' "$variant" "$hours" > "$run_dir/config.txt"
printf 'Run directory: %s\n' "$run_dir"

# The runner stops starting new cases at MAX_HOURS; the outer timeout is a safety net.
hard_limit=$(python -c "print(float('$hours') + 1.0)")
timeout --kill-after=30s "${hard_limit}h" "${PYTHON_BIN:-python}" -u -m anticipate.run_experiment --final \
  --model-url "${MODEL_URL:-http://127.0.0.1:8000/v1}" --variant "$variant" \
  --workers "${FREEWAY_WORKERS:-96}" --max-hours "$hours" --out "$run_dir/final.jsonl" \
  2>&1 | tee -a "$run_dir/final.log" || printf 'Runner exited with failures or a timeout; publishing what finished.\n'

github_git() {
  local auth
  auth=$(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 | tr -d '\n')
  GIT_TERMINAL_PROMPT=0 GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=credential.helper GIT_CONFIG_VALUE_0= \
    GIT_CONFIG_KEY_1=http.https://github.com/.extraHeader GIT_CONFIG_VALUE_1="Authorization: Basic $auth" \
    git "$@"
}

if github_git ls-remote --exit-code "$remote" "refs/heads/$branch" >/dev/null; then
  github_git fetch --no-tags "$remote" "refs/heads/$branch"
  base=$(git rev-parse FETCH_HEAD)
  publish_tree=$(mktemp -d "$run_dir/.publish.XXXXXXXX")
  git worktree add --detach "$publish_tree" "$base"
else
  publish_tree=$(mktemp -d "$run_dir/.publish.XXXXXXXX")
  git worktree add --detach "$publish_tree" "$revision"
fi
destination="results/freeway-anticipate-${run_dir##*/}"
mkdir -p "$publish_tree/$destination"
for file in source-commit.txt config.txt final.log; do
  [[ ! -f "$run_dir/$file" ]] || cp -- "$run_dir/$file" "$publish_tree/$destination/$file"
done
# Keep each Git object under GitHub's file limit; concatenate parts before gunzip.
gzip -c -- "$run_dir/final.jsonl" | split -b 40000000 - "$publish_tree/$destination/final.jsonl.gz.part-"
git -C "$publish_tree" add -f -- "$destination"
if ! git -C "$publish_tree" diff --cached --quiet; then
  GIT_AUTHOR_NAME="$git_name" GIT_AUTHOR_EMAIL="$git_email" \
    GIT_COMMITTER_NAME="$git_name" GIT_COMMITTER_EMAIL="$git_email" \
    git -C "$publish_tree" commit -q -m "Save Freeway anticipatory-reasoning results"
fi
github_git -C "$publish_tree" push "$remote" "HEAD:refs/heads/$branch"
printf 'Results pushed to %s (%s)\n' "$remote" "$branch"
