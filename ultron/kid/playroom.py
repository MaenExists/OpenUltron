"""The playroom: Ultron's childhood world.

A 10x10 room (8x8 floor, walls around) with 5-8 things in it. Ultron moves (stay/up/down/left/right).
Moving into a thing does what that thing does:
  food      is eaten (energy up, it disappears; new food appears later)
  hot       hurts (pain), Ultron does not move in
  pushable  is pushed one cell; a ball keeps rolling until it hits something
  animal    runs away; animals also wander by themselves
  other     blocks the way (bump)
Energy drains; at zero Ultron faints and wakes up rested. Every day ends with a picture book: pages with
1-4 things, often kinds that never appear in the room (lions, cows, plums, stoves...).

A scripted caregiver talks: about events ("ouch the fire is hot"), about what Ultron is near or what she
points at, and about things that are not there at all (facts, questions she answers herself, the body).
Ultron is never told what a sentence is about.

What Ultron gets per step (everything else stays inside the world):
  patches (S,7,7,3) pixels of each perceived thing  (S = 8 object slots + 2 slots for adjacent walls)
  present, relpos (dy,dx), motion (own displacement since last step), same (innate object tracking),
  pointed (the caregiver's pointing gesture: an innate gaze-following cue), body (energy, ate, pain, bump,
  faint, book), and the heard words.
"""
from __future__ import annotations

import numpy as np

from ultron.kid import lexicon as L

MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
N_ACT = 5
N_OBJ, N_WALL = 8, 2
S = N_OBJ + N_WALL
P = 7  # patch size
TEMPL = {k: np.array([[c == "#" for c in row] for row in v], np.float32) for k, v in L.SHAPES.items()}
COLOR_RGB = {k: np.array(v, np.float32) for k, v in L.COLORS.items()}


def render(kind: str, color: str | None, inst: np.ndarray, rng) -> np.ndarray:
    """One noisy 7x7 RGB view of a thing: jittered position, instance tint, brightness, sensor noise."""
    bg = 0.08 + 0.06 * rng.random()
    img = np.full((P, P, 3), bg, np.float32)
    t = TEMPL[kind]
    rgb = np.full(3, 0.45, np.float32) if kind == "wall" else np.clip(COLOR_RGB[color] + inst[:3], 0, 1) * inst[3]
    oy, ox = rng.integers(0, P - 4, 2)
    sub = img[oy:oy + 5, ox:ox + 5]
    img[oy:oy + 5, ox:ox + 5] = sub * (1 - t[..., None]) + t[..., None] * rgb
    img += rng.normal(0, 0.05, img.shape).astype(np.float32)
    return img


class Thing:
    __slots__ = ("kind", "color", "pos", "vel", "alive", "inst", "dead_for")

    def __init__(self, kind, color, pos, rng):
        self.kind, self.color = kind, color
        self.pos = np.array(pos)
        self.vel = np.zeros(2, np.int64)
        self.alive = True
        self.inst = np.concatenate([rng.normal(0, 0.05, 3), [rng.uniform(0.85, 1.1)]]).astype(np.float32)
        self.dead_for = 0

    @property
    def K(self):
        return L.KINDS[self.kind]


class Room:
    def __init__(self, seed=0, train=True, day_len=250, book_len=25, speak=0.3):
        self.rng = np.random.default_rng(seed)
        self.train = train
        self.day_len, self.book_len, self.speak = day_len, book_len, speak
        self.t = 0
        self.energy = 1.0
        self.new_day()

    # ---------- layout ----------
    def _color(self, kind):
        cols = [c for c in L.KINDS[kind].colors if not (self.train and (kind, c) in L.HELD_COMBOS)]
        return cols[self.rng.integers(len(cols))]

    def _free(self, exclude=()):
        occ = {tuple(o.pos) for o in self.things if o.alive} | {tuple(self.kid)} | set(exclude)
        free = [(y, x) for y in range(1, 9) for x in range(1, 9) if (y, x) not in occ]
        return np.array(free[self.rng.integers(len(free))])

    def new_day(self):
        self.book = False
        self.day_t = 0
        self.kid = self.rng.integers(1, 9, 2)
        self.things = []
        n = self.rng.integers(5, N_OBJ + 1)
        foods = ["apple", "banana", "bread"]
        kinds = [foods[self.rng.integers(3)] for _ in range(2)]
        if self.rng.random() < 0.6:
            kinds.append("fire")
        others = [k for k in L.ROOM_KINDS if k not in foods + ["fire"]]
        while len(kinds) < n:
            kinds.append(others[self.rng.integers(len(others))] if self.rng.random() < 0.75 else foods[self.rng.integers(3)])
        for k in kinds:
            self.things.append(Thing(k, self._color(k), self._free(), self.rng))
        self._reset_obs()

    def setup(self, things: list[tuple[str, str, tuple]], kid=(4, 4)):
        """Test scenes: explicit (kind, color, (y,x)) list; anything allowed (held-out combos, book kinds)."""
        self.book = False
        self.day_t = 0
        self.kid = np.array(kid)
        self.things = [Thing(k, c, p, self.rng) for k, c, p in things]
        self._reset_obs()

    def open_book(self, things=None):
        self.book = True
        self.book_t = 0
        self._page(things)

    def _page(self, things=None):
        if things is None:
            n = self.rng.integers(1, 5)
            kinds = [(L.BOOK_KINDS if self.rng.random() < 0.6 else L.ROOM_KINDS) for _ in range(n)]
            kinds = [ks[self.rng.integers(len(ks))] for ks in kinds]
            things = [(k, self._color(k)) for k in kinds]
        cells = self.rng.permutation(9)[:len(things)]
        self.kid = np.array([4, 4])
        self.things = [Thing(k, c, (3 + i // 3, 3 + i % 3), self.rng) for (k, c), i in zip(things, cells)]
        self._reset_obs()

    def _reset_obs(self):
        self.prev_pos = [o.pos.copy() for o in self.things]
        self.prev_walls = None
        self.events = {}
        self._new_page = True

    # ---------- dynamics ----------
    def _wall(self, p):
        return p[0] < 1 or p[0] > 8 or p[1] < 1 or p[1] > 8

    def _at(self, p):
        for i, o in enumerate(self.things):
            if o.alive and o.pos[0] == p[0] and o.pos[1] == p[1]:
                return i
        return None

    def _free_cell(self, p):
        return not self._wall(p) and self._at(p) is None and not (p == self.kid).all()

    def step(self, a: int):
        self.t += 1
        self._new_page = False
        ev = {"ate": None, "pain": None, "bump": False, "push": None, "roll": None, "flee": None, "faint": False}
        self.prev_pos = [o.pos.copy() for o in self.things]
        self.prev_alive = [o.alive for o in self.things]
        if self.book:
            self.book_t += 1
            if self.book_t % 5 == 0:
                self._page()
                self.prev_pos = [o.pos.copy() for o in self.things]
                self.prev_alive = [True] * len(self.things)
                self._new_page = True
            if self.book_t >= self.book_len:
                self.new_day()
                self._new_page = True
            self.events = ev
            return
        d = MOVES[a]
        pushed = None
        if a:
            tgt = self.kid + d
            i = self._at(tgt)
            if self._wall(tgt):
                ev["bump"] = True
            elif i is None:
                self.kid = tgt
            else:
                o = self.things[i]
                K = o.K
                if K.edible:
                    o.alive = False; o.dead_for = 0
                    self.energy = min(1.0, self.energy + 0.35)
                    self.kid = tgt
                    ev["ate"] = i
                elif K.hot:
                    ev["pain"] = i
                elif K.pushable:
                    if self._free_cell(tgt + d):
                        o.pos = tgt + d
                        self.kid = tgt
                        pushed = i
                        if K.rolls:
                            o.vel = d.copy(); ev["roll"] = i
                        else:
                            ev["push"] = i
                    else:
                        ev["bump"] = True
                elif K.animate:
                    dirs = [d] + [MOVES[j] for j in self.rng.permutation(np.arange(1, 5))]
                    for dd in dirs:
                        if self._free_cell(o.pos + dd):
                            o.pos = o.pos + dd; break
                    ev["flee"] = i
                else:
                    ev["bump"] = True
        for i, o in enumerate(self.things):
            if not o.alive:
                o.dead_for += 1
                if o.K.edible and o.dead_for > 40 and self.rng.random() < 0.05:   # new food appears
                    k = ["apple", "banana", "bread"][self.rng.integers(3)]
                    self.things[i] = Thing(k, self._color(k), self._free(), self.rng)
                    self.prev_alive[i] = False
                continue
            if i != pushed and o.vel.any():
                if self._free_cell(o.pos + o.vel):
                    o.pos = o.pos + o.vel
                else:
                    o.vel[:] = 0
            if o.K.animate and i != ev["flee"] and self.rng.random() < 0.15:
                dd = MOVES[self.rng.integers(1, 5)]
                if self._free_cell(o.pos + dd):
                    o.pos = o.pos + dd
        self.energy -= 0.005
        if self.energy <= 0:
            self.energy = 1.0
            ev["faint"] = True
        self.events = ev
        self.day_t += 1
        if self.day_t >= self.day_len:
            self.open_book()
            self._new_page = True

    # ---------- perception ----------
    def observe(self):
        pat = np.zeros((S, P, P, 3), np.float32)
        present = np.zeros(S, bool); same = np.zeros(S, bool); pointed = np.zeros(S, bool)
        relpos = np.zeros((S, 2), np.float32); motion = np.zeros(S, np.int64)
        newpage = getattr(self, "_new_page", True)
        for i, o in enumerate(self.things):
            if not o.alive:
                continue
            present[i] = True
            pat[i] = render(o.kind, o.color, o.inst, self.rng)
            relpos[i] = o.pos - self.kid
            if not newpage and i < len(self.prev_pos) and getattr(self, "prev_alive", [True] * 9)[i]:
                same[i] = True
                dd = o.pos - self.prev_pos[i]
                motion[i] = {(0, 0): 0, (-1, 0): 1, (1, 0): 2, (0, -1): 3, (0, 1): 4}.get(tuple(dd), 0)
        walls = []
        if not self.book:
            for j in range(1, 5):
                p = self.kid + MOVES[j]
                if self._wall(p):
                    walls.append(tuple(p))
        for j, p in enumerate(walls[:N_WALL]):
            s = N_OBJ + j
            present[s] = True
            pat[s] = render("wall", None, np.zeros(4, np.float32), self.rng)
            relpos[s] = np.array(p) - self.kid
            same[s] = self.prev_walls is not None and len(self.prev_walls) > j and self.prev_walls[j] == p
        self.prev_walls = walls
        ev = self.events
        body = np.array([self.energy, ev.get("ate") is not None, ev.get("pain") is not None, ev.get("bump", False),
                         ev.get("faint", False), self.book], np.float32)
        utter, ref = self.caregiver(present)
        utter = L.fix(utter) if utter else utter
        if ref is not None and ref >= 0 and self.rng.random() < (0.7 if self.book else 0.5):
            pointed[ref] = True
        return dict(cut=newpage, patches=pat, present=present, same=same, pointed=pointed, relpos=relpos, motion=motion,
                    body=body, utter=utter, ref=ref)

    # ---------- the caregiver ----------
    def _pick(self, opts):
        return opts[self.rng.integers(len(opts))]

    def _qa(self, k):
        pairs = L.qa_pairs(k, held_ok=not self.train)
        if not pairs:
            return None
        _, q, a = self._pick(pairs)
        return q + " " + a

    def about(self, i):
        o = self.things[i]
        r = self.rng.random()
        if r < 0.6:
            return self._pick(L.GROUNDED).format(k=o.kind, c=o.color)
        if r < 0.85:
            return self._pick(L.kind_statements(o.kind))
        return self._qa(o.kind) or self._pick(L.GROUNDED).format(k=o.kind, c=o.color)

    def absent(self):
        r = self.rng.random()
        if r < 0.15 and self.energy < 0.4:
            return self._pick(L.BODY["hungry"])
        k = self._pick(list(L.KINDS))
        if r < 0.55:
            return self._pick(L.kind_statements(k))
        if r < 0.8:
            return self._qa(k) or self._pick(L.GENERIC)
        return self._pick(L.GENERIC)

    def caregiver(self, present):
        """Returns (words or None, referent slot | -1 for 'not about anything here' | None for silence).
        The referent is the *world's* truth for evaluation; the mind never receives it."""
        ev = self.events
        for name in ("pain", "ate", "roll", "push", "flee"):
            i = ev.get(name)
            if i is not None and self.rng.random() < 0.85:
                return self._pick(L.EVENTS[name]).format(k=self.things[i].kind), i
        if ev.get("faint") and self.rng.random() < 0.85:
            return self._pick(L.BODY["faint"]), -1
        if self.rng.random() >= (0.7 if self.book else self.speak):
            return None, None
        objs = [i for i in range(len(self.things)) if present[i]]
        r = self.rng.random()
        if objs and r < (0.85 if self.book else 0.75):
            if not self.book and r < 0.45:
                dist = [np.abs(self.things[i].pos - self.kid).sum() for i in objs]
                i = objs[int(np.argmin(dist))]
            else:
                i = self._pick(objs)
            return self.about(i), i
        return self.absent(), -1


class Playroom:
    """B rooms side by side (B siblings growing up in parallel)."""

    def __init__(self, B=16, seed=0, train=True, **kw):
        self.rooms = [Room(seed * 1000 + b, train=train, **kw) for b in range(B)]
        self.B = B

    def observe(self):
        obs = [r.observe() for r in self.rooms]
        out = {k: np.stack([o[k] for o in obs]) for k in ("cut", "patches", "present", "same", "pointed", "relpos", "motion", "body")}
        out["utter"] = [o["utter"] for o in obs]
        out["ref"] = [o["ref"] for o in obs]
        return out

    def step(self, actions):
        for r, a in zip(self.rooms, actions):
            r.step(int(a))
        return self.observe()
