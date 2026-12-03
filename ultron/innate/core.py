"""Innate Core ("brainstem"): hand-coded drives and reflexes. NEVER trained.

This is the "encoded, not trained" part of Ultron. It decides what Ultron *wants*:

  curiosity  - learning progress: how much better the current cortex predicts an experience
               than its older self did. Unlearnable noise gives ~0 progress, so Ultron isn't
               captivated by randomness (the "noisy TV" problem).
  surprise   - small bonus for raw prediction error (helps early, before progress exists)
  novelty    - 1/sqrt(count) of how often it has sensed this exact view (decaying counts)
  homeostasis- drive reduction: reward when internal "hunger" drops, penalty for fainting
  hunger gate- hunger suppresses curiosity (a starving animal doesn't explore for fun)
  pain       - mild pain when bumping into walls or the ball
  boredom    - when curiosity has dried up, raise policy entropy so Ultron tries new things
  reflexes   - innate action biases that fade with age: approach visible food when hungry,
               don't walk into walls
"""
from __future__ import annotations

import zlib

import numpy as np

from ultron.world.gridworld import ACTIONS, FOOD, WALL, BALL


class RunningNorm:
    def __init__(self, beta=0.001):
        self.mean, self.var, self.beta, self.n = 0.0, 1.0, beta, 0

    def update(self, x: np.ndarray):
        m, v = float(np.mean(x)), float(np.var(x))
        if self.n == 0:
            self.mean, self.var = m, max(v, 1e-6)
        else:
            self.mean += self.beta * (m - self.mean)
            self.var += self.beta * (v + (m - self.mean) ** 2 - self.var)
        self.n += 1

    def scale(self, x):
        return x / (np.sqrt(self.var) + 1e-6)


class InnateCore:
    def __init__(self, cfg, n_envs: int, view: int, curiosity: bool = True):
        self.cfg = cfg
        self.B = n_envs
        self.v = view
        self.curiosity = curiosity
        self.counts = np.zeros(self.TABLE, np.float32)
        self.episodic: list[dict] = [dict() for _ in range(n_envs)]
        self.count_scale = 1.0          # global decay implemented as a growing scale
        self.norm_surprise = RunningNorm()
        self.norm_progress = RunningNorm()
        self.prev_drive = np.zeros(n_envs, np.float32)
        self.curio_short = np.zeros(n_envs, np.float32)
        self.curio_long = np.full(n_envs, 1e-3, np.float32)
        self.age = 0
        c = view // 2
        self._nbr = [(c + dy, c + dx) for dy, dx in ACTIONS]

    # ------------------------------------------------------------------ drives
    TABLE = 1 << 22  # fixed-size hashed count table (16 MB), shared by all siblings (one mind)

    def novelty(self, view: np.ndarray, new_map: np.ndarray | None = None) -> np.ndarray:
        """Place novelty: moving things (the ball) are masked out, so novelty is about *where* Ultron is.

        Episodic counts reset when Ultron moves to a new home; lifelong counts never reset.
        Novelty = episodic novelty, modulated by lifelong novelty (NGU-style).
        """
        place = np.where(view == BALL, 0, view).astype(np.int8)
        if new_map is not None:
            for b in np.nonzero(new_map)[0]:
                self.episodic[b].clear()
        epi = np.empty(self.B, np.float32)
        for b in range(self.B):
            k = place[b].tobytes()
            n = self.episodic[b].get(k, 0) + 1
            self.episodic[b][k] = n
            epi[b] = 1.0 / np.sqrt(n)
        life = self._lifelong(place)
        return epi * np.clip(1.0 + life, 1.0, 2.0) / 2.0

    def _lifelong(self, view: np.ndarray) -> np.ndarray:
        self.count_scale /= self.cfg.novelty_decay
        keys = np.array([zlib.crc32(view[b].tobytes()) % self.TABLE for b in range(self.B)])
        np.add.at(self.counts, keys, self.count_scale)
        out = 1.0 / np.sqrt(self.counts[keys] / self.count_scale)
        if self.count_scale > 1e6:  # renormalise to keep numbers finite
            self.counts /= self.count_scale
            self.count_scale = 1.0
        return out.astype(np.float32)

    def drive(self, energy):
        return (1.0 - energy) ** 2

    def satiety_gate(self, energy):
        """Hunger suppresses curiosity: fully curious when fed, not at all when starving."""
        c = self.cfg
        return np.clip((energy - c.hunger_floor) / max(c.hunger_full - c.hunger_floor, 1e-6), 0.0, 1.0)

    def reward(self, view, energy, died, err_now, err_old, bumped=None, new_map=None):
        """All arrays (B,). Returns total reward and a dict of components."""
        c = self.cfg
        self.age += 1
        nov = self.novelty(view, new_map)
        valid = err_now > 0
        if valid.any():
            self.norm_surprise.update(err_now[valid])
        scale = max(self.norm_surprise.mean, 1e-3)       # typical error, in nats
        surprise = np.clip(err_now / scale, 0, 3)
        # learning progress: improvement over the older self, in units of typical error
        progress = np.clip((err_old - err_now) / scale, 0, 3)

        d = self.drive(energy)
        homeo = (self.prev_drive - d) * 10.0
        homeo[died] = 0.0
        self.prev_drive = d

        if not self.curiosity:
            nov = nov * 0
            surprise = surprise * 0
            progress = progress * 0
        curio = c.w_novelty * nov + c.w_progress * progress + c.w_surprise * surprise
        if c.hunger_gates_curiosity:
            curio = curio * self.satiety_gate(energy)
        pain = c.w_pain * bumped.astype(np.float32) if bumped is not None else 0.0
        total = curio + c.w_homeostasis * homeo - c.death_penalty * died.astype(np.float32) - pain

        # boredom: short-term curiosity well below its long-term level
        self.curio_short += 0.05 * (curio - self.curio_short)
        self.curio_long += (1.0 / c.boredom_window) * (curio - self.curio_long)
        return total.astype(np.float32), {"novelty": nov, "progress": progress, "surprise": surprise, "pain": pain,
                                          "homeostasis": homeo, "curiosity": curio}

    def boredom(self) -> np.ndarray:
        return np.clip(1.0 - self.curio_short / (self.curio_long + 1e-6), 0.0, 1.0)

    # ---------------------------------------------------------------- reflexes
    def reflex_bias(self, view: np.ndarray, energy: np.ndarray) -> np.ndarray:
        """(B, n_actions) logit bias. Fades with age."""
        c = self.cfg
        B = view.shape[0]
        bias = np.zeros((B, len(ACTIONS)), np.float32)
        if not c.reflexes:
            return bias
        strength = c.reflex_strength * 0.5 ** (self.age / c.reflex_halflife)
        if strength < 1e-3:
            return bias
        # avoid walls/balls
        for a, (y, x) in enumerate(self._nbr):
            if a == 0:
                continue
            blocked = (view[:, y, x] == WALL) | (view[:, y, x] == BALL)
            bias[blocked, a] -= strength
        # hungry: approach nearest visible food
        hunger = np.clip((0.6 - energy) / 0.6, 0, 1)
        ctr = self.v // 2
        for b in np.nonzero(hunger > 0)[0]:
            food = np.argwhere(view[b] == FOOD)
            if len(food) == 0:
                continue
            dist = np.abs(food - ctr).sum(1)
            fy, fx = food[dist.argmin()]
            for a in range(1, len(ACTIONS)):
                ny, nx = ctr + ACTIONS[a][0], ctr + ACTIONS[a][1]
                if abs(fy - ny) + abs(fx - nx) < dist.min():
                    bias[b, a] += strength * hunger[b]
        return bias

    def state_dict(self):
        return {k: getattr(self, k) for k in ("counts", "count_scale", "prev_drive", "curio_short", "curio_long", "age", "episodic")} | {
            "ns": vars(self.norm_surprise), "np": vars(self.norm_progress)}

    def load_state_dict(self, s):
        for k in ("counts", "count_scale", "prev_drive", "curio_short", "curio_long", "age"):
            setattr(self, k, s[k])
        self.episodic = s.get("episodic", self.episodic)
        self.norm_surprise.__dict__.update(s["ns"])
        self.norm_progress.__dict__.update(s["np"])
