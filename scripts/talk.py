"""Talk with a grown-up Ultron about a room it has never seen.

  python scripts/talk.py runs/kid/main

You see the room (numbers mark the things; Ultron sees only pixels). Type:
  new                     a new room (may contain never-seen color combos and picture-book things)
  look N                  point at thing N for Ultron (joint attention), then ask "what is this ?"
  where is the red ball ? Ultron points
  is a cow an animal ?    any question; Ultron answers in words
  say                     Ultron points at things and names them by itself
  touch N                 Ultron says what it expects would happen if it touched thing N (its world model)
  quit
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ultron.kid import lexicon as L  # noqa: E402
from ultron.kid import eval as E  # noqa: E402
from ultron.kid.life import load_mind  # noqa: E402

ANSI = {"red": 196, "green": 34, "blue": 27, "yellow": 226, "white": 255, "brown": 130, "purple": 93,
        "orange": 208, "pink": 218}


def show(things, kid=(4, 4)):
    grid = [["  ." for _ in range(8)] for _ in range(8)]
    for i, (k, c, (y, x)) in enumerate(things):
        grid[y - 1][x - 1] = f"\033[38;5;{ANSI[c]}m{i:>2d}●\033[0m"
    grid[kid[0] - 1][kid[1] - 1] = " \033[1mU\033[0m "
    print("\n".join("".join(r) for r in grid))
    print("  ".join(f"{i}={c} {k}" for i, (k, c, _) in enumerate(things)) + "   (you see this; Ultron sees pixels)")


def main():
    mind = load_mind(sys.argv[1] if len(sys.argv) > 1 else "runs/kid/main")
    rng = np.random.default_rng()
    known = set(mind.vocab.words)

    def new_scene():
        kinds = list(L.KINDS)
        th = E.rand_things(rng, int(rng.integers(3, 6)), kinds=kinds, combos_ok=True)
        return th, E.Scene(mind, th, seed=int(rng.integers(1 << 30)))

    things, sc = new_scene()
    show(things)
    attended = None
    while True:
        try:
            line = input("you> ").strip().lower()
        except EOFError:
            break
        if not line:
            continue
        if line == "quit":
            break
        if line == "new":
            things, sc = new_scene(); attended = None; show(things); continue
        w = line.replace("?", " ?").split()
        if w[0] == "look" and len(w) == 2 and w[1].isdigit() and int(w[1]) < len(things):
            attended = int(w[1]); print("ultron> (looks at it)"); continue
        if w[0] == "touch" and len(w) == 2 and w[1].isdigit() and int(w[1]) < len(things):
            i = int(w[1])
            rel = np.array(things[i][2]) - np.array((4, 4))
            from ultron.kid.mind import geo_feats
            geo = sc.geo.clone(); geo[0, i] = geo_feats(np.array([[-1.0, 0.0]]), np.array([0]))[0]
            disp, ev = mind.wm_logits(sc.e, geo, torch.tensor([1]), torch.zeros(1))
            pe = ev[0, i].sigmoid(); pd = disp[0, i].softmax(-1)
            print(f"ultron (world model)> if I touch it: eat {pe[0]:.0%}, hurt {pe[1]:.0%}, it moves {1 - pd[0] - pd[5]:.0%}, "
                  f"blocked {pe[2]:.0%}")
            continue
        if w[0] == "say":
            for i in range(len(things)):
                print(f"ultron> (points at {i}) {mind.generate('', sc.ctx[i]) or '...'}")
            continue
        unknown = [x for x in w if x not in known]
        if unknown:
            print(f"ultron> ?  (never heard: {' '.join(unknown)})"); continue
        q = L.fix(" ".join(w))
        if q.startswith("where is"):
            toks = torch.from_numpy(mind.vocab.batch([q]))
            lp = mind.seq_logp(toks, sc.ctx[None, :len(things)])[0]
            i = int(lp.argmax()); p = lp.softmax(-1)[i]
            print(f"ultron> (points at {i}) there   [{p:.0%} sure]"); continue
        if attended is not None and ("this" in w or "it" in w):
            ctx = sc.ctx[attended]
        else:
            ctx = E.answer(mind, sc, q)
        print("ultron> " + (mind.generate(q, ctx) or "..."))


if __name__ == "__main__":
    main()
