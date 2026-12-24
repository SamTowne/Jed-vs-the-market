#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

# Optional coding-agent hook (e.g. Claude Code) for direct Karpathy loop on train.py
if [[ -n "${AUTORESEARCH_AGENT_CMD:-}" ]]; then
  eval "$AUTORESEARCH_AGENT_CMD"
fi

# Run daily Karpathy autoresearch cycle + portfolio decision + scoreboard publish via uv
if command -v uv >/dev/null 2>&1; then
  exec caffeinate -i uv run run_daily.py --publish
fi

PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python3"
fi
exec "$PYTHON_BIN" "$REPO_DIR/run_daily.py" --publish
