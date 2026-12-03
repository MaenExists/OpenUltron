"""Summarise runs: python scripts/report.py runs/e1_cur runs/e1_nocur ..."""
from __future__ import annotations

import json
import sys
from pathlib import Path

EVAL_KEYS = ("coverage", "deaths_per_1k", "meals_per_1k", "bumps_per_1k", "mean_energy")
LOG_KEYS = ("sps", "err", "cell_acc", "ball_recall", "changed_acc", "progress", "novelty", "boredom", "reflex", "rss_mb")


def rows(run: Path, event: str):
    f = run / "metrics.jsonl"
    if not f.exists():
        return []
    return [r for r in map(json.loads, f.read_text().splitlines()) if r.get("event") == event]


def main():
    for run in map(Path, sys.argv[1:]):
        print(f"\n=== {run.name}")
        ev = rows(run, "eval")
        if ev:
            print("steps     " + " ".join(f"{k[:12]:>12}" for k in EVAL_KEYS))
            for r in ev:
                print(f"{r['steps']:<9} " + " ".join(f"{r.get(k, float('nan')):>12.3f}" for k in EVAL_KEYS))
        lg = rows(run, "log")
        if lg:
            r = lg[-1]
            print("last log @", r["steps"], " ".join(f"{k}={r.get(k)}" for k in LOG_KEYS if k in r))


if __name__ == "__main__":
    main()
