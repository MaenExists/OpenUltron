"""Probe a saved brain: is the competence learned, or carried by reflexes and randomness?

  python scripts/probe.py runs/e4_cur
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from ultron import config as C, persistence  # noqa: E402
from ultron.eval.milestones import exploration, survival  # noqa: E402
from ultron.life import Ultron, UltronAgent  # noqa: E402


def main():
    run = Path(sys.argv[1])
    torch.set_num_threads(1)
    cfg = C.load(None, json.loads((run / "config.json").read_text()))
    with tempfile.TemporaryDirectory() as d:
        u = Ultron(cfg, d)
        u.load_state_dict(persistence.load(run / "ultron.pt"))
        print(f"{run.name} @ {u.steps} steps")
        for greedy in (False, True):
            for refl in (True, False):
                u.cfg.innate.reflexes = refl
                e = exploration(UltronAgent(u, greedy=greedy), cfg.world)
                s = survival(UltronAgent(u, greedy=greedy), cfg.world, steps=1000)
                print(f"  {'greedy ' if greedy else 'sampled'} reflexes={'on ' if refl else 'off'} "
                      f"coverage={e['coverage']:.0%} faints/1k={s['deaths_per_1k']:.2f} "
                      f"meals/1k={s['meals_per_1k']:.0f} bumps/1k={s['bumps_per_1k']:.0f}", flush=True)


if __name__ == "__main__":
    main()
