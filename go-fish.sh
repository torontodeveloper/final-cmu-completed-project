#!/bin/sh
set -eu
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
AGENT_DIR="$PROJECT_DIR/../job-application-agent"
cd "$PROJECT_DIR"
# One run at a time: shares the agent's browser profile, so use the same lock
# as the agent's daily.sh. exec keeps this PID, so the lock covers the run;
# a stale pidfile from a finished run is ignored.
LOCK=/tmp/jobagent.pid
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then
  echo "job agent already running (pid $(cat "$LOCK")); skipping this run"
  exit 0
fi
echo $$ > "$LOCK"
if [ -f "$AGENT_DIR/.env" ]; then
  set -a
  . "$AGENT_DIR/.env"
  set +a
fi
# Hands-off by default. Flags you pass come later and win, e.g.
# ./go-fish.sh --no-auto-submit --no-skip-captcha
# Use the project's venv when present (launchd runs without your shell setup).
PYTHON=python
[ -x "$PROJECT_DIR/.venv/bin/python" ] && PYTHON="$PROJECT_DIR/.venv/bin/python"
exec "$PYTHON" main.py --auto-submit --skip-captcha "$@"
