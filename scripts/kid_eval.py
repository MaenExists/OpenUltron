"""Test a grown-up kid (frozen) on held-out scenes, combos, questions and book-only things.

  python scripts/kid_eval.py runs/kid/main [--untrained] [--json out.json] [--verbose]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from ultron.kid import eval as E  # noqa: E402
from ultron.kid.life import Kid, KidCfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--untrained", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()
    torch.set_num_threads(2)
    kid = Kid(KidCfg(B=1, capacity=16), None if a.untrained else a.run)
    kid.mind.eval()
    r = E.full(kid.mind, kid.act, seed=a.seed)
    print(E.summary(r))
    if a.verbose:
        for k in ("naming_seen_kinds_new_scenes", "naming_heldout_color_combos", "naming_book_kinds_in_room"):
            print(f"\n{k}:"); print("\n".join("  " + x for x in r[k]["examples"]))
        print("\nheld-out questions:"); print("\n".join("  " + x for x in r["qa_heldout"]["answers"]))
        print("\ntouch beliefs [P(eat), P(pain), P(moves), P(bump)]:")
        for k, v in r["touch_beliefs"].items():
            print(f"  {k:7s} {v}  truth {list(E.truth(k))}")
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    main()
