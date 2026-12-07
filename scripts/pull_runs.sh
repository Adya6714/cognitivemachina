#!/usr/bin/env bash
# Pull runs/<run_id>/ from a JarvisLabs GPU instance to local disk via rsync and verify SHA-256 sums.
# Usage:
#   scripts/pull_runs.sh <user@host> [run_id] [remote_repo_dir] [local_runs_dir]
# Optional env:
#   SSH_PORT=22 (JarvisLabs often assigns a custom SSH port)
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <user@host> [run_id] [remote_repo_dir] [local_runs_dir]" >&2
  exit 2
fi

REMOTE="$1"
RUN_ID="${2:-}"
REMOTE_REPO="${3:-~/cognitivemachina}"
LOCAL_RUNS="${4:-runs}"
SSH_PORT="${SSH_PORT:-22}"
SSH_OPTS=(-p "$SSH_PORT")

if [ -n "$RUN_ID" ]; then
  REMOTE_TARGET="${REMOTE_REPO}/runs/${RUN_ID}"
  LOCAL_TARGET="${LOCAL_RUNS}/${RUN_ID}"
  mkdir -p "$LOCAL_TARGET"
  echo "[1/3] Generating remote SHA256SUMS in ${REMOTE}:${REMOTE_TARGET}..."
  ssh "${SSH_OPTS[@]}" "$REMOTE" "cd ${REMOTE_REPO} && uv run python scripts/verify_run.py --generate runs/${RUN_ID}"
  echo "[2/3] Rsyncing ${REMOTE}:${REMOTE_TARGET}/ -> ${LOCAL_TARGET}/..."
  rsync -avz --progress -e "ssh -p ${SSH_PORT}" "${REMOTE}:${REMOTE_TARGET}/" "${LOCAL_TARGET}/"
  echo "[3/3] Verifying local SHA256SUMS..."
  uv run python scripts/verify_run.py --verify "${LOCAL_TARGET}"
  echo "VERIFIED OK: ${LOCAL_TARGET}"
else
  mkdir -p "$LOCAL_RUNS"
  echo "[1/3] Generating remote SHA256SUMS for all runs under ${REMOTE}:${REMOTE_REPO}/runs..."
  ssh "${SSH_OPTS[@]}" "$REMOTE" "cd ${REMOTE_REPO} && for d in runs/*; do [ -d \"\$d\" ] && uv run python scripts/verify_run.py --generate \"\$d\"; done"
  echo "[2/3] Rsyncing ${REMOTE}:${REMOTE_REPO}/runs/ -> ${LOCAL_RUNS}/..."
  rsync -avz --progress -e "ssh -p ${SSH_PORT}" "${REMOTE}:${REMOTE_REPO}/runs/" "${LOCAL_RUNS}/"
  echo "[3/3] Verifying local SHA256SUMS..."
  for d in "${LOCAL_RUNS}"/*; do
    [ -d "$d" ] && uv run python scripts/verify_run.py --verify "$d"
  done
  echo "VERIFIED OK: all runs under ${LOCAL_RUNS}"
fi
