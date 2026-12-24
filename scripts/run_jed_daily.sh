#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python3"
fi

# Optional external agent hook (e.g. Claude Code) before daily pipeline
if [[ -n "${AUTORESEARCH_AGENT_CMD:-}" ]]; then
  eval "$AUTORESEARCH_AGENT_CMD"
fi

# Run daily Karpathy autoresearch cycle + portfolio decision + scoreboard publish
exec "$PYTHON_BIN" "$REPO_DIR/run_daily.py" --publish
