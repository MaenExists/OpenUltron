"""Word comprehension probe: does *hearing* a word change what Ultron expects to see?

Takes remembered moments where neither food nor ball is in view, then replays the last percept with the caregiver
saying "ball", "food", or nothing, and compares the cortex's predicted probability of each object appearing
in the next view.

  python scripts/words.py runs/e6_words
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ultron import config as C, persistence  # noqa: E402
from ultron.life import Ultron, _seq_batch_to_feats  # noqa: E402
from ultron.world.gridworld import BALL, FOOD, WORDS  # noqa: E402


@torch.no_grad()
def main():
    run = Path(sys.argv[1])
    torch.set_num_threads(1)
    cfg = C.load(None, json.loads((run / "config.json").read_text()))
    with tempfile.TemporaryDirectory() as d:
        u = Ultron(cfg, d)
        u.load_state_dict(persistence.load(run / "ultron.pt"))
        cx = u.brain.cortex
        b = u.memory.sample(1024, 8)
        last = b["view"][:, -1]
        keep = ~((last == BALL) | (last == FOOD)).any(-1) & ~b["reset"].any(-1)
        b = {k: (v[keep] if torch.is_tensor(v) else v) for k, v in b.items()}
        n = int(keep.sum())
        res = {}
        for label, word in (("silence", None), ("hears 'food'", WORDS[FOOD]), ("hears 'ball'", WORDS[BALL])):
            bb = dict(b)
            utter = bb["utter"].clone()
            utter[:, -1] = 0 if word is None else torch.tensor(list(word))
            bb["utter"] = utter
            feats, sal, view, body = _seq_batch_to_feats(bb, u.N, text=True)
            T1 = view.shape[1]
            z = cx.encode(feats, sal).view(n, T1, -1)
            h = bb["h0"]
            for t in range(T1):
                h = cx.step(z[:, t], h)
            grid = cx.predict(h, torch.zeros(n, dtype=torch.long))[0].softmax(-1)  # next view if it stays still
            res[label] = (grid[..., FOOD].sum(-1).mean().item(), grid[..., BALL].sum(-1).mean().item())
        print(f"{run.name} @ {u.steps} steps — {n} moments with nothing in view")
        print(f"{'':16} {'expected food cells':>20} {'expected ball cells':>20}")
        for k, (f, bl) in res.items():
            print(f"{k:16} {f:20.3f} {bl:20.3f}")


if __name__ == "__main__":
    main()
