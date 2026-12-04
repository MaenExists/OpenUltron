"""Hardware ceiling of the no-RL Ultron on this machine.

For each brain size (and world size), in a fresh process: parameters, env-steps/s while living and learning
(1 thread and all threads), and peak RAM. Stops doubling the brain once it can no longer keep up with the real
world (live audio: 8 gazes x ~12 frames/s ~= 96 env-steps/s) on all threads, or peak RAM passes the budget.

  python scripts/bench_plan.py [--seconds 40] [--budget-mb 2500]
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REALTIME_SPS = 96


def child(spec):
    sys.path.insert(0, str(ROOT))
    import torch
    from ultron import config as C
    from ultron.life import Ultron
    torch.set_num_threads(spec["threads"])
    m, size = spec["mult"], spec["size"]
    over = {"cortex": {"kind": "fast", "d": 64 * m, "hidden": 128 * m, "salience_weight": 4.0, "event_weight": 10.0},
            "policy": {"mode": "plan", "habit": False, "path_integration": True, "plan_k": spec["k"],
                       "plan_horizon": spec["h"], "rollout": 8, "w_novelty": 2.0, "w_food": 5.0, "w_food_sight": 3.0},
            "world": {"size": size, "n_food": max(4, 4 * (size // 12) ** 2), "n_balls": max(1, (size // 12) ** 2),
                      "relocate_every": 500 * (size // 12) ** 2},
            "life": {"n_envs": 8, "threads": spec["threads"], "log_every": 10**9, "min_free_mb": 0},
            "memory": {"capacity_per_env": 20000, "sleep_every": 10**9}}
    cfg = C.load(None, over)
    with tempfile.TemporaryDirectory(dir=ROOT / "runs") as d:
        u = Ultron(cfg, d)
        if spec.get("full_memory"):   # worst case of a long life: every memory slot written
            mem = u.memory
            for k in mem.ARRAYS:
                getattr(mem, k).fill(0)
            mem.size, mem.ptr = mem.C, 0
        u.live(16)
        t, n = time.time(), 0
        while time.time() - t < spec["seconds"]:
            u.live(16); n += 16
        sps = n * 8 / (time.time() - t)
        print(json.dumps({"params_M": round(sum(p.numel() for p in u.brain.parameters()) / 1e6, 2),
                          "sps": round(sps, 1),
                          "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}))


def run(spec):
    out = subprocess.run([sys.executable, __file__, "--child", json.dumps(spec)], capture_output=True, text=True)
    if out.returncode != 0:
        return {"error": out.stderr.strip().splitlines()[-1] if out.stderr else f"exit {out.returncode}"}
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child")
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--budget-mb", type=float, default=2500)
    a = ap.parse_args()
    if a.child:
        return child(json.loads(a.child))
    allt = os.cpu_count()
    for size, k, h in ((12, 1, 1), (24, 3, 2), (48, 3, 2)):
        m = 1
        while True:
            row = {"world": f"{size}x{size}", "brain": f"{m}x", "plan": f"{k}x{h}"}
            for th in (1, allt):
                r = run({"mult": m, "size": size, "k": k, "h": h, "threads": th, "seconds": a.seconds})
                if "error" in r:
                    row[f"error_{th}t"] = r["error"]; break
                row.update({"params_M": r["params_M"], f"sps_{th}t": r["sps"],
                            "peak_rss_mb": max(row.get("peak_rss_mb", 0), r["peak_rss_mb"])})
            row["realtime"] = row.get(f"sps_{allt}t", 0) >= REALTIME_SPS
            print(json.dumps(row), flush=True)
            if "error_1t" in row or f"error_{allt}t" in row or not row["realtime"] or row["peak_rss_mb"] > a.budget_mb:
                break
            m *= 2
            if size > 12 and m > 4:   # big worlds: the brain curve is measured on 12x12
                break


if __name__ == "__main__":
    main()
