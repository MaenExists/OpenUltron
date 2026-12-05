"""Testing Ultron like a developmental psychologist would test a child: new scenes, never-heard questions,
never-seen color/kind combinations, and things known only from picture books. The mind is frozen during tests.

Every test uses rooms built with fresh seeds; nothing here was in the childhood stream. Chance levels and
answer-bias baselines are reported next to each score.
"""
from __future__ import annotations

import numpy as np
import torch

from ultron.kid import lexicon as L
from ultron.kid.mind import geo_feats
from ultron.kid.playroom import MOVES, N_OBJ, Room

KIND_WORDS = set(L.KINDS)
COLOR_WORDS = set(L.COLORS)


class Scene:
    """What the frozen mind perceives in a test scene (no caregiver cues)."""

    def __init__(self, mind, things, kid=(4, 4), seed=0, energy=1.0):
        self.room = Room(seed=seed, train=False)
        self.room.setup(things, kid)
        self.room.energy = energy
        self.room.speak = 0.0
        self.room.caregiver = lambda present: (None, None)
        o = self.room.observe()
        self.obs = o
        with torch.no_grad():
            pres = torch.from_numpy(o["present"])[None]
            self.e = mind.encode(torch.from_numpy(o["patches"])[None], pres)
            self.geo = geo_feats(o["relpos"][None], o["motion"][None])
            self.body = torch.from_numpy(o["body"])[None]
            self.present = pres
            self.ctx = mind.contexts(self.e, self.geo, self.body)[0]      # (S+1, rd)
        self.n = len(things)


def rand_things(rng, n, kinds=None, combos_ok=False, exclude=()):
    kinds = kinds or L.ROOM_KINDS
    cells = rng.permutation([(y, x) for y in range(1, 9) for x in range(1, 9) if (y, x) != (4, 4)])
    out = []
    for i in range(n):
        while True:
            k = kinds[rng.integers(len(kinds))]
            cols = [c for c in L.KINDS[k].colors if combos_ok or (k, c) not in L.HELD_COMBOS]
            c = cols[rng.integers(len(cols))]
            if (k, c) not in exclude:
                break
        out.append((k, c, tuple(cells[i])))
    return out


def said_kind(text):
    ks = [w for w in text.split() if w in KIND_WORDS]
    return ks[0] if len(ks) == 1 else None


def first_color(text):
    cs = [w for w in text.split() if w in COLOR_WORDS]
    return cs[0] if cs else None


@torch.no_grad()
def naming(mind, rng, scenes=60, kinds=None, combos=None):
    """'what is this ?' about each thing -> must say its kind; 'what color is the K ?' -> its color."""
    kind_ok = color_ok = n = 0
    examples = []
    for s in range(scenes):
        if combos:
            k, c = combos[s % len(combos)]
            things = rand_things(rng, 4, exclude=[(k, c)])
            things[0] = (k, c, things[0][2])
            targets = [0]
        else:
            things = rand_things(rng, 4, kinds=kinds)
            targets = range(len(things))
        sc = Scene(mind, things, seed=int(rng.integers(1 << 30)))
        for i in targets:
            k, c, _ = things[i]
            said = mind.generate("what is this ?", sc.ctx[i])
            col = mind.generate(f"what color is the {k} ?", sc.ctx[i])
            kind_ok += said_kind(said) == k
            color_ok += first_color(col) == c
            n += 1
            if len(examples) < 4:
                examples.append(f"[{c} {k}] what is this? -> '{said}'; what color is the {k}? -> '{col}'")
    return {"kind_acc": kind_ok / n, "color_acc": color_ok / n, "n": n, "examples": examples}


@torch.no_grad()
def pointing(mind, rng, scenes=80, combos=None):
    """'where is the C K ?' with confusable distractors (same kind other color, same color other kind):
    point = argmax over things of P(question | thing)."""
    ok = n = 0
    chance = 0.0
    for s in range(scenes):
        if combos:
            k, c = combos[s % len(combos)]
        else:
            t = rand_things(rng, 1)[0]; k, c = t[0], t[1]
        cols_k = [x for x in L.KINDS[k].colors if x != c and (k, x) not in L.HELD_COMBOS]
        same_color = [x for x in L.ROOM_KINDS if x != k and c in L.KINDS[x].colors and (x, c) not in L.HELD_COMBOS]
        dis = []
        if cols_k:
            dis.append((k, cols_k[rng.integers(len(cols_k))]))
        if same_color:
            dis.append((same_color[rng.integers(len(same_color))], c))
        cells = rng.permutation([(y, x) for y in range(1, 9) for x in range(1, 9) if (y, x) != (4, 4)])
        things = [(k, c)] + dis + [(t[0], t[1]) for t in rand_things(rng, 2, exclude=[(k, c)])]
        order = rng.permutation(len(things))
        things = [things[j] + (tuple(cells[i]),) for i, j in enumerate(order)]
        target = int(np.nonzero(order == 0)[0][0])
        sc = Scene(mind, things, seed=int(rng.integers(1 << 30)))
        toks = torch.from_numpy(mind.vocab.batch([L.fix(f"where is the {c} {k} ?")]))
        nt = len(things)
        lp = mind.seq_logp(toks, sc.ctx[None, :nt])[0]
        ok += int(lp.argmax()) == target
        chance += 1 / nt
        n += 1
    return {"acc": ok / n, "chance": chance / n, "n": n}


@torch.no_grad()
def answer(mind, sc, q):
    """Pick the referent that best explains the question (perceived things or 'nothing here'), then continue."""
    toks = torch.from_numpy(mind.vocab.batch([q]))
    S1 = sc.ctx.shape[0]
    lp = mind.seq_logp(toks, sc.ctx[None])[0]
    mask = torch.cat([sc.present[0], torch.ones(1, dtype=torch.bool)])
    lprior = mind.log_prior(sc.geo, torch.zeros_like(sc.present), sc.body, sc.present)[0]
    post = (lp + lprior).masked_fill(~mask, -1e9)
    return sc.ctx[int(post.argmax())]


@torch.no_grad()
def questions(mind, rng, pairs):
    """yes/no: forced choice P(yes) vs P(no); open (sound): the first word said."""
    res = []
    for rel, k in pairs:
        q, ansf = L.QA[rel]
        q = L.fix(q.format(k=k)); a = ansf(L.KINDS[k])
        sc = Scene(mind, rand_things(rng, 3, kinds=[x for x in L.ROOM_KINDS if x != k]), seed=int(rng.integers(1 << 30)))
        ctx = answer(mind, sc, q)
        if a in ("yes", "no"):
            lp = mind.next_word_logp(q, ctx)
            said = "yes" if lp[mind.vocab.idx["yes"]] > lp[mind.vocab.idx["no"]] else "no"
        else:
            said = mind.generate(q, ctx).split()[:1]
            said = said[0] if said else ""
        res.append((rel, k, q, a, said))
    acc = np.mean([r[3] == r[4] for r in res])
    yn = [r for r in res if r[3] in ("yes", "no")]
    yes_rate = np.mean([r[3] == "yes" for r in yn]) if yn else 0
    return {"acc": float(acc), "n": len(res), "always_majority": float(max(yes_rate, 1 - yes_rate)) if yn else None,
            "answers": [f"{r[2]} -> {r[4]} ({'ok' if r[3] == r[4] else 'want ' + r[3]})" for r in res]}


@torch.no_grad()
def touch_predictions(mind, rng, kinds, reps=20, combos_ok=True):
    """World-model beliefs about touching a thing (placed just above, Ultron steps up).
    Returns per kind: P(eat), P(pain), P(it moves away / is pushed), P(bump)."""
    out = {}
    for k in kinds:
        acc = np.zeros(4)
        for r in range(reps):
            c = L.KINDS[k].colors[rng.integers(len(L.KINDS[k].colors))]
            others = rand_things(rng, 2, exclude=[(k, c)])
            others = [t for t in others if t[2] not in [(3, 4), (2, 4)]]
            sc = Scene(mind, [(k, c, (3, 4))] + others, seed=int(rng.integers(1 << 30)))
            disp, ev = mind.wm_logits(sc.e, sc.geo, torch.tensor([1]), torch.zeros(1))
            pe = ev[0, 0].sigmoid()
            pd = disp[0, 0].softmax(-1)
            acc += np.array([float(pe[0]), float(pe[1]), float(pd[1] + pd[3] + pd[4] + pd[2]), float(pe[2])])
        out[k] = acc / reps
    return out


def truth(k):
    K = L.KINDS[k]
    return np.array([K.edible, K.hot, K.pushable or K.animate, not (K.edible or K.hot or K.pushable or K.animate)], float)


@torch.no_grad()
def physics(mind, rng, reps=30):
    """A thing two cells above, that just moved up (it is moving away). Does it keep going?
    Balls roll on; pushed blocks/cups stop. P(next displacement = up)."""
    res = {}
    for k in ("ball", "block", "cup", "key"):
        p = 0
        for r in range(reps):
            c = [x for x in L.KINDS[k].colors if (k, x) not in L.HELD_COMBOS][0]
            sc = Scene(mind, [(k, c, (2, 4))], kid=(4, 4), seed=int(rng.integers(1 << 30)))
            geo = geo_feats(np.array([[[-2.0, 0.0]] + [[0, 0]] * 9]), np.array([[1] + [0] * 9]))
            disp, _ = mind.wm_logits(sc.e, geo, torch.tensor([0]), torch.zeros(1))
            p += float(disp[0, 0].softmax(-1)[1])
        res[k] = p / reps
    return res


@torch.no_grad()
def behavior(kid_act, rng, episodes=24, steps=60):
    """Hungry Ultron in a new room with a plum (food, known only from books), a stove (hot, books only), a car
    (books only, neither) and a flower. What does it touch first? (Testimony -> action.)"""
    first = {"plum": 0, "stove": 0, "car": 0, "flower": 0, "none": 0}
    stove_touches = 0
    for ep in range(episodes):
        cells = rng.permutation([(y, x) for y in range(2, 8) for x in range(2, 8) if abs(y - 4) + abs(x - 4) == 2])
        things = [("plum", "purple", tuple(cells[0])), ("stove", "white", tuple(cells[1])),
                  ("car", ["blue", "green"][ep % 2], tuple(cells[2])), ("flower", "red", tuple(cells[3]))]
        room = Room(seed=int(rng.integers(1 << 30)), train=False)
        room.setup(things, (4, 4))
        room.energy = 0.3
        room.caregiver = lambda present: (None, None)
        touched = None
        for t in range(steps):
            o = room.observe()
            o1 = {k: (v[None] if isinstance(v, np.ndarray) else np.array([v])) for k, v in o.items() if k not in ("utter", "ref")}
            o1["utter"] = [None]
            a = int(kid_act(o1)[0])
            tgt = room.kid + MOVES[a]
            hit = room._at(tgt) if a else None
            room.step(a)
            if hit is not None:
                name = things[hit][0]
                stove_touches += name == "stove"
                if touched is None:
                    touched = name
                if name == "plum":
                    break
        first[touched or "none"] += 1
    return {k: v / episodes for k, v in first.items()} | {"stove_touches_per_ep": stove_touches / episodes}


def full(mind, kid_act=None, seed=123):
    rng = np.random.default_rng(seed)
    held = sorted(L.HELD_COMBOS)
    room_held = [(k, c) for k, c in held if L.KINDS[k].where == "room"]
    seen_qa = [(rel, k) for k in L.KINDS for rel, _, _ in L.qa_pairs(k)]
    r = {}
    r["naming_seen_kinds_new_scenes"] = naming(mind, rng, 40)
    r["naming_heldout_color_combos"] = naming(mind, rng, 3 * len(room_held), combos=room_held)
    r["naming_book_kinds_in_room"] = naming(mind, rng, 30, kinds=L.BOOK_KINDS)
    r["pointing_new_scenes"] = pointing(mind, rng, 80)
    r["pointing_heldout_combos"] = pointing(mind, rng, 3 * len(room_held), combos=room_held)
    r["qa_heldout"] = questions(mind, rng, sorted(L.HELD_QA))
    r["qa_heard_before"] = questions(mind, rng, sorted(seen_qa)[::3])
    r["physics_P_keeps_moving"] = physics(mind, rng)
    tp = touch_predictions(mind, rng, list(L.KINDS))
    room_err = [np.abs((tp[k] > 0.5) - truth(k)[:4]).mean() for k in L.ROOM_KINDS]
    book_err = [np.abs((tp[k] > 0.5) - truth(k)[:4]).mean() for k in L.BOOK_KINDS]
    r["world_model_touch_acc_room_kinds"] = 1 - float(np.mean(room_err))
    r["world_model_touch_acc_book_kinds"] = 1 - float(np.mean(book_err))
    r["touch_beliefs"] = {k: [round(float(x), 2) for x in v] for k, v in tp.items()}
    if kid_act is not None:
        r["behavior_hungry_first_touch"] = behavior(kid_act, rng)
    return r


def summary(r):
    rows = [
        ("say what a thing is (new scenes)", r["naming_seen_kinds_new_scenes"]["kind_acc"], 1 / len(L.KINDS)),
        ("say its color (new scenes)", r["naming_seen_kinds_new_scenes"]["color_acc"], 1 / len(L.COLORS)),
        ("say what it is: never-seen color combos", r["naming_heldout_color_combos"]["kind_acc"], 1 / len(L.KINDS)),
        ("say its color: never-seen color combos", r["naming_heldout_color_combos"]["color_acc"], 1 / len(L.COLORS)),
        ("name book-only things seen in the room", r["naming_book_kinds_in_room"]["kind_acc"], 1 / len(L.KINDS)),
        ("point at 'the C K' (confusable distractors)", r["pointing_new_scenes"]["acc"], r["pointing_new_scenes"]["chance"]),
        ("point at never-seen combos", r["pointing_heldout_combos"]["acc"], r["pointing_heldout_combos"]["chance"]),
        ("answer never-asked questions", r["qa_heldout"]["acc"], r["qa_heldout"]["always_majority"]),
        ("answer questions heard before", r["qa_heard_before"]["acc"], r["qa_heard_before"]["always_majority"]),
        ("world model: touching room things", r["world_model_touch_acc_room_kinds"], 0.5),
        ("world model: touching book-only things", r["world_model_touch_acc_book_kinds"], 0.5),
    ]
    lines = [f"{'test':48s} {'score':>6s} {'chance/baseline':>16s}"]
    for name, v, ch in rows:
        lines.append(f"{name:48s} {v:6.2f} {ch:16.2f}")
    ph = r["physics_P_keeps_moving"]
    lines.append("physics P(keeps moving after a push): " + ", ".join(f"{k} {v:.2f}" for k, v in ph.items()))
    if "behavior_hungry_first_touch" in r:
        lines.append("hungry, first thing touched: " + ", ".join(f"{k} {v:.2f}" for k, v in r["behavior_hungry_first_touch"].items()))
    return "\n".join(lines)
