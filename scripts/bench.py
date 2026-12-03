"""Measure speed and memory of brain configurations on this machine.

  python scripts/bench.py [--steps 600]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultron import config as C  # noqa: E402
from ultron.life import Ultron  # noqa: E402

BASE = {"cortex": {"spatial": 8, "salience_weight": 4.0}, "world": {"relocate_every": 500},
        "memory": {"capacity_per_env": 20000, "sleep_every": 10**9}, "life": {"log_every": 10**9, "threads": 2}}

CONFIGS = {
    "v0 (current)": {},
    "wm x2": {"life": {"wm_updates_per_rollout": 2}},
    "cortex M": {"cortex": {"d": 96, "ff": 192, "hidden": 192, "layers": 3}},
    "cortex L": {"cortex": {"d": 128, "ff": 256, "hidden": 256, "layers": 4}},
    "cortex XL": {"cortex": {"d": 192, "ff": 384, "hidden": 384, "layers": 4}},
    "envs 64": {"life": {"n_envs": 64}},
}


def merge(a, b):
    out = json.loads(json.dumps(a))
    for k, v in b.items():
        out.setdefault(k, {}).update(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    for name, over in CONFIGS.items():
        if a.only and name not in a.only:
            continue
        cfg = C.load(None, merge(BASE, over))
        with tempfile.TemporaryDirectory() as d:
            u = Ultron(cfg, d)
            n_params = sum(p.numel() for p in u.brain.parameters())
            u.live(64)  # warm-up
            t = time.time()
            u.live(a.steps)
            dt = time.time() - t
            sps = a.steps * cfg.life.n_envs / dt
            print(json.dumps({"config": name, "params": n_params, "env_steps_per_s": round(sps),
                              "hours_per_1M_steps_per_sibling": round(1e6 * cfg.life.n_envs / sps / 3600, 1),
                              "rss_mb": round(u.guard.rss_mb()), "replay_mb": round(u.memory.nbytes() / 2**20),
                              "free_mb": round(u.guard.free_mb())}), flush=True)
            del u


if __name__ == "__main__":
    main()
