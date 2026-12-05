"""The childhood stream must never contain held-out material (otherwise the tests would measure memory)."""
import numpy as np

from ultron.kid import lexicon as L
from ultron.kid.playroom import Playroom


def _childhood(steps=3000, B=8):
    w = Playroom(B, seed=5, train=True)
    combos, utts = set(), []
    for _ in range(steps):
        for r in w.rooms:
            combos |= {(o.kind, o.color) for o in r.things if o.alive}
            if not r.book:
                assert all(L.KINDS[o.kind].where == "room" for o in r.things), "book-only kind in the room"
        o = w.step(np.random.randint(0, 5, B))
        utts += [u for u in o["utter"] if u]
    return combos, utts


def test_no_heldout_material_in_childhood():
    combos, utts = _childhood()
    assert not combos & L.HELD_COMBOS
    held_q = {L.fix(L.QA[rel][0].format(k=k)) for rel, k in L.HELD_QA}
    for u in utts:
        assert not any(u.startswith(q) for q in held_q), u
        assert not (" breathe" in u and u != "animals breathe" and not u.startswith("does a")), u
    for c, k in [(c, k) for k, c in L.HELD_COMBOS]:
        assert not any(f"{c} {k}" in u for u in utts)
    assert len(set(utts)) > 300


def test_vocab_covers_childhood():
    V = set(L.vocabulary())
    _, utts = _childhood(300, 4)
    for u in utts:
        assert set(u.split()) <= V, u
