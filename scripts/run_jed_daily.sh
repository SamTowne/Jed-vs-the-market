#!/usr/bin/env bash
set -euo pipefail

export HOME="${HOME:-/Users/st}"
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$HOME/.pyenv/shims:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

# Load local secrets/overrides (e.g. GH_TOKEN PAT for launchd where macOS Keychain is unavailable)
for env_file in "$HOME/.config/jed-vs-the-market/.env" "$REPO_DIR/.env"; do
  if [[ -f "$env_file" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$env_file"
    set +a
  fi
done

if [[ -z "${GH_TOKEN:-}" && -z "${GITHUB_TOKEN:-}" ]]; then
  echo "[auth] Warning: GH_TOKEN/GITHUB_TOKEN is not set; gh release create will rely on gh Keychain auth (which may fail in launchd)." >&2
fi

# Pre-run git sync: pull latest main if clean, on main, and online (never abort local/offline runs)
sync_git_main() {
  if [[ "${SKIP_GIT_SYNC:-0}" == "1" ]]; then
    return 0
  fi
  if ! command -v git >/dev/null 2>&1 || [[ ! -d .git ]]; then
    return 0
  fi
  local branch
  branch="$(git symbolic-ref --short HEAD 2>/dev/null || true)"
  if [[ "$branch" != "main" ]]; then
    echo "[git-sync] Skipping pull: on branch '$branch' (not main)."
    return 0
  fi
  if [[ -n "$(git status --porcelain 2>/dev/null)" ]]; then
    echo "[git-sync] Skipping pull: working tree has uncommitted changes."
    return 0
  fi
  if git fetch origin main --tags >/dev/null 2>&1; then
    if ! git pull --rebase origin main >/dev/null 2>&1; then
      echo "[git-sync] Rebase conflict; aborting rebase and continuing with local HEAD."
      git rebase --abort >/dev/null 2>&1 || true
    fi
  else
    echo "[git-sync] Offline or remote unreachable; continuing with local HEAD."
  fi
}

sync_git_main

# Optional coding-agent hook (e.g. Claude Code) for direct Karpathy loop on train.py
if [[ -n "${AUTORESEARCH_AGENT_CMD:-}" ]]; then
  eval "$AUTORESEARCH_AGENT_CMD"
fi

# Run daily Karpathy autoresearch cycle + portfolio decision + scoreboard publish via uv
if command -v uv >/dev/null 2>&1; then
  caffeinate -i uv run run_daily.py --publish
else
  PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
  if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="python3"
  fi
  "$PYTHON_BIN" "$REPO_DIR/run_daily.py" --publish
fi

# Post-release sync so local repo + tags are ready for the next launchd invocation
sync_git_main
