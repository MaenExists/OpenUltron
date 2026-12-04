#!/usr/bin/env bash
# Stop Ultron runs whose run directory starts with the given prefix (matches python processes only).
#   scripts/stop.sh runs/c2c_
for prefix in "$@"; do
  ps -eo pid,args | awk -v p="$prefix" '$2 ~ /python/ && $3 ~ /scripts\/run.py/ && index($5, p) == 1 {print $1}' | xargs -r kill
done
