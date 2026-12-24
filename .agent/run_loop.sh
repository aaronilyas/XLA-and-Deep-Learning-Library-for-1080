#!/usr/bin/env bash
set -euo pipefail

# Outer-loop harness for unattended multi-thread autonomous execution.
# Usage: AGENT_CMD="claude -p" ./run_loop.sh   (or set AGENT_CMD to your CLI agent command)
AGENT_CMD="${AGENT_CMD:-agy}"
STATE_FILE=".agent/STATE.md"
PROMPT="Read MASTER_PROMPT.md, .agent/HANDOFF.md, .agent/STATE.md, and .agent/EXPERIMENTS.md. Set .agent/STATE.md Line 1 to STATUS: IN_PROGRESS and resume autonomous execution from the exact next action without repeating completed work or exhausted experiments."

while true; do
  if [[ ! -f "$STATE_FILE" ]]; then
    echo "ERROR: $STATE_FILE not found." >&2
    exit 1
  fi
  STATUS_LINE="$(head -n 1 "$STATE_FILE" | tr -d '\r')"
  echo "[run_loop] $(date -Is) $STATUS_LINE"

  case "$STATUS_LINE" in
    "STATUS: COMPLETE")
      echo "[run_loop] All phases complete. Exiting."
      exit 0
      ;;
    "STATUS: HANDOFF_REQUIRED"|"STATUS: IN_PROGRESS")
      echo "[run_loop] Launching fresh agent session..."
      # shellcheck disable=SC2086
      $AGENT_CMD "$PROMPT"
      ;;
    *)
      echo "[run_loop] Unrecognized status header: $STATUS_LINE" >&2
      exit 1
      ;;
  esac
  sleep 2
done
