"""World v0: a vectorized, partially observed gridworld.

Each of B parallel worlds ("siblings") has:
  - walls (border + random interior), connected free space
  - food that restores energy and respawns at a random spot (inherently unpredictable)
  - balls that bounce deterministically (learnable dynamics, needs memory of velocity)
  - an agent with energy that decays every step; at 0 energy it faints and respawns

Cell codes seen by the agent: 0 empty, 1 wall, 2 food, 3 ball. The agent is always at the
centre of its egocentric view and is not drawn.
"""
from __future__ import annotations

from collections import deque

import numpy as np

EMPTY, WALL, FOOD, BALL = 0, 1, 2, 3
N_CELL_TYPES = 4
ACTIONS = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int64)  # stay, up, down, left, right
N_ACTIONS = len(ACTIONS)
WORD_LEN = 4
WORDS = {FOOD: b"food", BALL: b"ball"}  # the caregiver's vocabulary (raw bytes)


class GridWorld:
    def __init__(self, cfg, n_envs: int, seed: int = 0):
        self.cfg = cfg
        self.B = n_envs
        self.S = cfg.size
        self.r = cfg.view // 2
        self.rng = np.random.default_rng(seed)
        self.grid = np.zeros((self.B, self.S, self.S), dtype=np.int8)
        self.agent = np.zeros((self.B, 2), dtype=np.int64)
        self.balls = np.zeros((self.B, cfg.n_balls, 2), dtype=np.int64)
        self.vel = np.zeros((self.B, cfg.n_balls, 2), dtype=np.int64)
        self.energy = np.zeros(self.B, dtype=np.float32)
        self.age_in_map = np.zeros(self.B, dtype=np.int64)
        self._bidx = np.arange(self.B)
        self._ar = np.arange(cfg.view)
        self.utter = np.zeros((self.B, WORD_LEN), dtype=np.uint8)
        self.word_arr = {k: np.frombuffer(v, dtype=np.uint8) for k, v in WORDS.items()}

    # ------------------------------------------------------------------ maps
    def _random_free(self, b: int, exclude: set | None = None):
        free = np.argwhere(self.grid[b] == EMPTY)
        exclude = exclude or set()
        occupied = {tuple(self.agent[b])} | {tuple(p) for p in self.balls[b]} | exclude
        for _ in range(64):
            p = free[self.rng.integers(len(free))]
            if tuple(p) not in occupied:
                return p
        # fall back to exhaustive search
        for p in free[self.rng.permutation(len(free))]:
            if tuple(p) not in occupied:
                return p
        raise RuntimeError("no free cell")

    def _connected(self, g: np.ndarray) -> bool:
        free = np.argwhere(g == EMPTY)
        if len(free) == 0:
            return False
        seen = {tuple(free[0])}
        q = deque([tuple(free[0])])
        while q:
            y, x = q.popleft()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (y + dy, x + dx)
                if g[n] == EMPTY and n not in seen:
                    seen.add(n)
                    q.append(n)
        return len(seen) == len(free)

    def new_map(self, b: int):
        S, c = self.S, self.cfg
        while True:
            g = np.zeros((S, S), dtype=np.int8)
            g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = WALL
            inner = self.rng.random((S - 2, S - 2)) < c.wall_density
            g[1:-1, 1:-1][inner] = WALL
            if self._connected(g):
                break
        self.grid[b] = g
        self.agent[b] = (-1, -1)
        self.balls[b] = -1
        self.agent[b] = self._random_free(b)
        for i in range(c.n_balls):
            self.balls[b, i] = self._random_free(b)
            self.vel[b, i] = self.rng.choice([-1, 1], size=2)
        for _ in range(c.n_food):
            p = self._random_free(b)
            self.grid[b, p[0], p[1]] = FOOD
        self.age_in_map[b] = 0

    def reset(self):
        for b in range(self.B):
            self.new_map(b)
        self.energy[:] = self.cfg.energy_max
        return self.observe()

    # ----------------------------------------------------------------- step
    def _ball_blocked(self, b_idx, pos, ball_i):
        y, x = pos[:, 0], pos[:, 1]
        cell = self.grid[b_idx, y, x]
        blocked = (cell == WALL) | (cell == FOOD)
        blocked |= (self.agent[b_idx, 0] == y) & (self.agent[b_idx, 1] == x)
        for j in range(self.cfg.n_balls):
            if j != ball_i:
                blocked |= (self.balls[b_idx, j, 0] == y) & (self.balls[b_idx, j, 1] == x)
        return blocked

    def step(self, actions: np.ndarray):
        c, B = self.cfg, self.B
        b = self._bidx
        actions = np.asarray(actions, dtype=np.int64)
        target = self.agent + ACTIONS[actions]
        cell = self.grid[b, target[:, 0], target[:, 1]]
        ball_hit = np.zeros(B, dtype=bool)
        for i in range(c.n_balls):
            ball_hit |= (self.balls[:, i, 0] == target[:, 0]) & (self.balls[:, i, 1] == target[:, 1])
        moving = actions != 0
        blocked = moving & ((cell == WALL) | ball_hit)
        self.agent = np.where(blocked[:, None], self.agent, target)

        ate = moving & ~blocked & (cell == FOOD)
        self.energy -= c.energy_decay
        self.energy[ate] = np.minimum(self.energy[ate] + c.food_value, c.energy_max)
        for e in np.nonzero(ate)[0]:
            self.grid[e, self.agent[e, 0], self.agent[e, 1]] = EMPTY
            p = self._random_free(e)
            self.grid[e, p[0], p[1]] = FOOD

        # balls bounce: try (dy,dx), (dy,-dx), (-dy,dx), (-dy,-dx)
        for i in range(c.n_balls):
            v = self.vel[:, i]
            moved = np.zeros(B, dtype=bool)
            for sy, sx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                cand_v = v * np.array([sy, sx])
                cand = self.balls[:, i] + cand_v
                ok = ~moved & ~self._ball_blocked(b, cand, i)
                self.balls[ok, i] = cand[ok]
                self.vel[ok, i] = cand_v[ok]
                moved |= ok

        died = self.energy <= 0
        for e in np.nonzero(died)[0]:
            self.agent[e] = (-1, -1)
            self.agent[e] = self._random_free(e)
            self.energy[e] = c.energy_max

        self.age_in_map += 1
        new_map = np.zeros(B, dtype=bool)
        if c.relocate_every:
            for e in np.nonzero(self.age_in_map >= c.relocate_every)[0]:
                self.new_map(e)
                new_map[e] = True

        obs = self.observe()
        info = {"ate": ate, "died": died, "bumped": blocked, "new_map": new_map}
        return obs, info

    # ------------------------------------------------------------ observe
    def canvas(self) -> np.ndarray:
        g = self.grid.copy()
        for i in range(self.cfg.n_balls):
            g[self._bidx, self.balls[:, i, 0], self.balls[:, i, 1]] = BALL
        return g

    def observe(self) -> dict:
        r = self.r
        padded = np.pad(self.canvas(), ((0, 0), (r, r), (r, r)), constant_values=WALL)
        rows = self.agent[:, 0:1] + self._ar[None]          # (B, v) in padded coords
        cols = self.agent[:, 1:2] + self._ar[None]
        view = padded[self._bidx[:, None, None], rows[:, :, None], cols[:, None, :]]
        obs = {"view": view.astype(np.int64), "energy": self.energy / self.cfg.energy_max}
        if getattr(self.cfg, "caregiver", False):
            obs["utter"] = self._caregiver(view)
        return obs

    def _caregiver(self, view):
        """Sometimes names one object type that is currently in Ultron's view."""
        self.utter[:] = 0
        speak = self.rng.random(self.B) < self.cfg.speak_prob
        hidden_mode = self.cfg.speak_mode == "mixed"
        canvas = self.canvas() if hidden_mode else None
        R = self.cfg.near_radius
        for b in np.nonzero(speak)[0]:
            if hidden_mode and self.rng.random() < 0.5:
                # name something near but out of sight: words now carry information the eyes don't
                y, x = self.agent[b]
                ys, xs = slice(max(0, y - R), y + R + 1), slice(max(0, x - R), x + R + 1)
                near = canvas[b, ys, xs].copy()
                cy, cx = y - max(0, y - R), x - max(0, x - R)
                near[max(0, cy - self.r):cy + self.r + 1, max(0, cx - self.r):cx + self.r + 1] = 0  # blank the view
                cands = [t for t in WORDS if (near == t).any()]
            else:
                cands = [t for t in WORDS if (view[b] == t).any()]
            if cands:
                self.utter[b] = self.word_arr[cands[self.rng.integers(len(cands))]]
        return self.utter.copy()

    def free_cells(self, b: int) -> int:
        return int((self.grid[b] != WALL).sum())

    # ------------------------------------------------------------ persistence
    def state_dict(self) -> dict:
        return {k: getattr(self, k).copy() for k in ("grid", "agent", "balls", "vel", "energy", "age_in_map")} | {
            "rng": self.rng.bit_generator.state}

    def load_state_dict(self, s: dict):
        for k in ("grid", "agent", "balls", "vel", "energy", "age_in_map"):
            setattr(self, k, np.array(s[k]))
        self.rng.bit_generator.state = s["rng"]
