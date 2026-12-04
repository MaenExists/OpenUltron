"""Real-world ceiling: which (brain, gazes, scene) still keeps up with live sound?

Runs each configuration for ~30 s on the microphone and reports frames processed per second vs frames produced.
Keeping up = processing >= 90% of the frames the microphone produces (otherwise frames are skipped).

  python scripts/bench_real.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from ultron import config as C  # noqa: E402
from ultron.life import Ultron  # noqa: E402

CONFIGS = [  # (brain multiplier, gazes, scene width)
    (2, 8, 32), (4, 8, 32), (2, 16, 32), (4, 16, 32), (2, 8, 64), (4, 8, 64), (8, 8, 32),
]


def main(seconds=30):
    torch.set_num_threads(2)
    for m, g, w in CONFIGS:
        cfg = C.load(None, {
            "world": {"kind": "real", "real_source": "mic", "size": w, "relocate_every": 0},
            "cortex": {"kind": "fast", "d": 64 * m, "hidden": 128 * m, "salience_weight": 4.0},
            "policy": {"mode": "plan", "habit": False, "mask_ball": False, "path_integration": True,
                       "plan_k": 1, "plan_horizon": 1, "rollout": 8},
            "innate": {"reflexes": False},
            "life": {"n_envs": g, "threads": 2, "log_every": 10**9, "min_free_mb": 0},
            "memory": {"capacity_per_env": 20000, "sleep_every": 10**9}})
        with tempfile.TemporaryDirectory(dir=ROOT / "runs") as d:
            u = Ultron(cfg, d)
            u.live(16)
            mic = u.world.cam
            f0, s0, t0 = mic.count, u.steps, time.time()
            while time.time() - t0 < seconds:
                u.live(8)
            dt = time.time() - t0
            produced = (mic.count - f0) / dt
            processed = (u.steps - s0) / dt
            print(json.dumps({"brain": f"{m}x", "gazes": g, "scene": f"{mic.h}x{mic.w}",
                              "frames_per_s_mic": round(produced, 1), "frames_per_s_ultron": round(processed, 1),
                              "keeps_up": processed >= 0.9 * produced,
                              "env_steps_per_s": round(processed * g)}), flush=True)
            mic.close()
            del u


if __name__ == "__main__":
    main()
