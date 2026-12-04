"""Measured hardware limits of the no-RL Ultron on this machine.

1. Compute saturation: P lives in parallel (2x brain, 1 thread each); total env-steps/s vs P.
   The machine is saturated when adding a life no longer adds throughput.
2. Memory ceiling: double the brain until it no longer fits in *available physical RAM* (swap does not count:
   a brain living in swap is past the hardware). Each size is checked before launch with a measured estimate
   (fixed overhead measured at 1x + 16 bytes/param for weights, grads and Adam); sizes that fit are run.

  python scripts/bench_limits.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "scripts" / "bench_plan.py"


def spec(mult, threads, seconds, size=12, k=1, h=1, full=False):
    return json.dumps({"mult": mult, "size": size, "k": k, "h": h, "threads": threads, "seconds": seconds,
                       "full_memory": full})


def child(s):
    return subprocess.Popen([sys.executable, str(BENCH), "--child", s], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def collect(p):
    out, err = p.communicate()
    if p.returncode != 0:
        return {"error": (err.strip().splitlines() or [f"exit {p.returncode}"])[-1]}
    return json.loads(out.strip().splitlines()[-1])


def params_of(mult):
    sys.path.insert(0, str(ROOT))
    from ultron import config as C
    from ultron.cortex.fast import FastCortex
    from ultron.ips.percept import IPS
    cfg = C.load(None, {"cortex": {"kind": "fast", "d": 64 * mult, "hidden": 128 * mult}})
    cx = FastCortex(IPS(cfg.world, 1).specs, cfg.cortex)
    n = sum(p.numel() for p in cx.parameters())
    del cx
    return n


def main():
    only_memory = "--memory" in sys.argv
    print("# compute saturation: parallel lives, 2x brain, 1 thread each", flush=True)
    prev = 0
    for P in (() if only_memory else (1, 2, 3, 4)):   # 6 lives (~6.6 GB) only thrashes swap on a 3.8 GB machine
        procs = [child(spec(2, 1, 40)) for _ in range(P)]
        rs = [collect(p) for p in procs]
        tot = sum(r.get("sps", 0) for r in rs)
        print(json.dumps({"lives": P, "total_env_steps_per_s": round(tot, 1),
                          "per_life": [r.get("sps") for r in rs], "gain_vs_prev": round(tot - prev, 1)}), flush=True)
        prev = tot

    print("# memory ceiling: brain doubling until it does not fit in available RAM", flush=True)
    # full episodic memory (every slot written) + one checkpoint copy of it. Per remembered moment: percept, salience,
    # body, action, flags, priority (~74 bytes) + the float16 mind state (2 bytes x state size)
    def replay_mb(m):
        return 2 * 20000 * 8 * (74 + 2 * (128 * m + 64 * m)) / 2**20

    base = collect(child(spec(1, 4, 15, full=True)))
    overhead_mb = base["peak_rss_mb"] - params_of(1) * 16 / 2**20 - replay_mb(1)
    m = 1
    while True:
        n = params_of(m)
        need = overhead_mb + n * 16 / 2**20 + replay_mb(m)
        avail = psutil.virtual_memory().available / 2**20
        row = {"brain": f"{m}x", "params_M": round(n / 1e6, 1), "replay_mb": round(replay_mb(m)),
               "est_need_mb": round(need), "available_mb": round(avail)}
        if need > avail - 200:
            row["fits"] = False
            print(json.dumps(row), flush=True)
            break
        t = time.time()
        r = collect(child(spec(m, 4, 20, full=True)))
        row.update(**r, wall_s=round(time.time() - t))
        row["fits"] = "error" not in r and r["peak_rss_mb"] <= avail     # judged by the measured peak
        print(json.dumps(row), flush=True)
        if not row["fits"]:
            break
        m *= 2


if __name__ == "__main__":
    main()
