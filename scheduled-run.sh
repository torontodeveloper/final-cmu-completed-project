#!/bin/sh
# Launched by launchd (com.kevin.gofish) at login and every 15 minutes while
# the laptop is awake, so it fires soon after the lid opens. Applies only when
# the last scheduled run was at least GOFISH_MIN_HOURS ago (default 6).
set -eu
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
STAMP="$PROJECT_DIR/logs/.last_scheduled_run"
MIN_HOURS=${GOFISH_MIN_HOURS:-6}
mkdir -p "$PROJECT_DIR/logs"

now=$(date +%s)
last=$(cat "$STAMP" 2>/dev/null || echo 0)
if [ $((now - last)) -lt $((MIN_HOURS * 3600)) ]; then
  exit 0  # ran recently; stay quiet
fi

# Just-woken laptops often have no network yet: wait up to ~3 minutes.
tries=0
until curl -sfI --max-time 5 https://huggingface.co >/dev/null 2>&1; do
  tries=$((tries + 1))
  if [ "$tries" -ge 18 ]; then
    echo "$(date): no network; will retry at the next check"
    exit 0
  fi
  sleep 10
done

echo "$now" > "$STAMP"
echo "=== scheduled run $(date) ==="
exec "$PROJECT_DIR/go-fish.sh"
