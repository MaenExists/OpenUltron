"""Watch Ultron live in the terminal (frozen brain, fresh map).

  python scripts/watch.py runs/e1_cur [--steps 200] [--delay 0.1]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ultron import config as C  # noqa: E402
from ultron.life import Ultron, UltronAgent  # noqa: E402
from ultron.world.gridworld import GridWorld, BALL, FOOD, WALL  # noqa: E402

GLYPH = {0: "  ", WALL: "██", FOOD: "🍎", BALL: "⚽"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--delay", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=4242)
    a = ap.parse_args()
    run = Path(a.run)
    cfg = C.load(None, json.loads((run / "config.json").read_text()))
    cfg.life.n_envs = 1
    u = Ultron(cfg, run)
    s = __import__("ultron.persistence", fromlist=["load"]).load(run / "ultron.pt")
    u.brain.load_state_dict(s["brain"], strict=False)
    u.innate.age = s["innate"]["age"]
    wc = copy.deepcopy(cfg.world)
    wc.relocate_every = 0
    w = GridWorld(wc, 1, seed=a.seed)
    obs = w.reset()
    agent = UltronAgent(u)
    agent.reset(1)
    visited, info = set(), None
    for t in range(a.steps):
        obs, info = w.step(agent.act(obs, info))
        visited.add(tuple(w.agent[0]))
        g = w.canvas()[0]
        lines = []
        for y in range(w.S):
            row = ""
            for x in range(w.S):
                if (y, x) == tuple(w.agent[0]):
                    row += "🤖"
                elif g[y, x] == 0 and (y, x) in visited:
                    row += "··"
                else:
                    row += GLYPH[int(g[y, x])]
            lines.append(row)
        cov = len(visited) / w.free_cells(0)
        print("\033[H\033[J" + "\n".join(lines) +
              f"\nstep {t + 1}  energy {obs['energy'][0]:.2f}  coverage {cov:.0%}  "
              f"{'ATE ' if info['ate'][0] else ''}{'FAINTED' if info['died'][0] else ''}", flush=True)
        time.sleep(a.delay)


if __name__ == "__main__":
    main()
