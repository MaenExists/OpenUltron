#!/usr/bin/env bash
# Overnight driver: wait for e5/e7, run probes, then the final scale-up (e8: Cortex L + words), then probe it.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/overnight_results.txt
while pgrep -f "run.py --run runs/e[57]_" >/dev/null; do sleep 30; done
{
  echo "=== $(date) e5/e7 finished"
  $PY scripts/report.py runs/e4_cur runs/e5_scaled runs/e7_words
  $PY scripts/probe.py runs/e5_scaled
  $PY scripts/probe.py runs/e7_words
  $PY scripts/words.py runs/e7_words
} >> "$OUT" 2>&1
$PY scripts/run.py --run runs/e8_large --steps 60000 life.threads=2 world.caregiver=true world.speak_mode=mixed \
  memory.capacity_per_env=15000 memory.sleep_every=15000 world.relocate_every=500 cortex.spatial=8 \
  cortex.salience_weight=4.0 innate.reflex_halflife=20000 cortex.d=128 cortex.ff=256 cortex.hidden=256 \
  cortex.layers=4 life.wm_updates_per_rollout=2 > runs/e8_large.log 2>&1
{
  echo "=== $(date) e8 finished"
  $PY scripts/report.py runs/e8_large
  $PY scripts/probe.py runs/e8_large
  $PY scripts/words.py runs/e8_large
} >> "$OUT" 2>&1
