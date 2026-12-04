"""Compute-to-competence: train until Ultron first meets the bar on fresh maps, report training CPU-seconds.

  python scripts/c2c.py NAME [key.sub=value ...]
Bar: exploration coverage >= 0.75 and faints <= 0.3 per 1k steps (evaluation CPU excluded).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from ultron import config as C  # noqa: E402
from ultron.eval.milestones import evaluate  # noqa: E402
from ultron.life import Ultron, UltronAgent  # noqa: E402

BASE = {"cortex": {"kind": "fast", "salience_weight": 4.0, "event_weight": 10.0},
        "policy": {"mode": "plan", "habit": False, "plan_k": 3, "plan_horizon": 4, "rollout": 8, "w_novelty": 2.0,
                   "w_food": 5.0, "w_food_sight": 3.0, "path_integration": True},
        "world": {"relocate_every": 500}, "innate": {"reflex_halflife": 20000},
        "life": {"n_envs": 8, "threads": 1, "log_every": 10**9, "min_free_mb": 0},
        "memory": {"capacity_per_env": 10000, "sleep_every": 15000}}


def merge(a, b):
    for k, v in b.items():
        a[k] = merge(a.get(k, {}), v) if isinstance(v, dict) else v
    return a


def main():
    name, over = sys.argv[1], C.parse_dotted(sys.argv[2:])
    every, max_steps = int(os.environ.get("C2C_EVERY", 500)), int(os.environ.get("C2C_MAX", 15000))
    cfg = C.load(None, merge(json.loads(json.dumps(BASE)), over))
    torch.set_num_threads(1)
    tmp = Path(__file__).resolve().parents[1] / "runs" / "sweep" / "tmp"   # on disk: /tmp is RAM-backed and small
    tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as d:
        u = Ultron(cfg, d)
        train = 0.0
        while u.steps < max_steps:
            t = time.process_time(); u.live(every); train += time.process_time() - t
            r = evaluate(UltronAgent(u), cfg.world, n_envs=int(os.environ.get("C2C_EVAL_ENVS", 16)), survival_steps=1000)
            ok = r["coverage"] >= 0.75 and r["deaths_per_1k"] <= 0.3
            print(json.dumps({"name": name, "steps": u.steps, "train_cpu_s": round(train, 1),
                              "coverage": round(r["coverage"], 3), "faints": round(r["deaths_per_1k"], 2),
                              "meals": round(r["meals_per_1k"], 1), "competent": ok}), flush=True)
            if ok:
                return


if __name__ == "__main__":
    main()
