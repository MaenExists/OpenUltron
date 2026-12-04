"""Run (or resume) a life of Ultron.

  python scripts/run.py --run runs/v0 [--config configs/v0.yaml] [--steps N] [key.sub=value ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultron import config as C  # noqa: E402
from ultron.eval.milestones import evaluate  # noqa: E402
from ultron.life import Ultron, UltronAgent  # noqa: E402


EVAL_CPU = [0.0]


def eval_hook(u: Ultron):
    t = time.process_time()
    L = u.cfg.life
    r = evaluate(UltronAgent(u), u.cfg.world, n_envs=L.eval_envs, survival_steps=L.eval_survival_steps)
    r.pop("coverage_curve", None)
    EVAL_CPU[0] += time.process_time() - t
    train_cpu = time.process_time() - EVAL_CPU[0]
    u.log({"event": "eval", "steps": u.steps, "train_cpu_s": round(train_cpu, 1),
           **{k: round(v, 4) for k, v in r.items()}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    run = Path(a.run)
    saved = run / "config.json"
    if saved.exists():
        cfg = C.load(None, json.loads(saved.read_text()))
    else:
        cfg = C.load(a.config, C.parse_dotted(a.overrides))
        run.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(cfg.to_dict(), indent=1))
    u = Ultron(cfg, run, eval_hook=None if a.no_eval else eval_hook)
    resumed = u.try_resume()
    u.log({"event": "start", "resumed": resumed, "steps": u.steps,
           "params_cortex": sum(p.numel() for p in u.brain.cortex.parameters()),
           "params_policy": sum(p.numel() for p in u.brain.policy.parameters()),
           "memory_mb": round(u.memory.nbytes() / 2**20)})
    status = u.live(a.steps)
    u.log({"event": "end", "status": status, "steps": u.steps})


if __name__ == "__main__":
    main()
