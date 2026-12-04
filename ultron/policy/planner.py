"""Planner: choosing actions without reinforcement learning.

Ultron imagines short futures with its own cortex and scores them with its hand-coded innate drives.
No rewards are learned, and there is no value function or policy gradient. The only thing that learns is the
cortex, by predicting its senses (self-supervised). This is model-predictive control or active inference
rather than RL.

For each sibling: candidate action sequences = every first action × K random continuations, horizon H.
Each step of a rollout:  pred = cortex.predict(h, a);  percept' = imagined(pred);  h = gru(encode(percept'), h)
and the score adds, discounted:
    food     hunger × P(ate)
    pain    -P(bump)
    novelty  place novelty of the predicted view (episodic counts, vectorized hashing)
    info     expected information gain: entropy of predicted static cells (the ball is masked, so no noisy TV)
The chosen action is the first action of the best-scoring sequence (softmax with a low temperature).
"""
from __future__ import annotations

import numpy as np
import torch

from ultron.world.gridworld import ACTIONS, BALL, FOOD, N_ACTIONS

def cell_softmax(grid: torch.Tensor) -> torch.Tensor:
    """softmax over the 4 cell types of (M, N, 4) logits. ~3x faster on CPU than softmax(-1) on a size-4 last dim."""
    return grid.transpose(1, 2).contiguous().softmax(1).transpose(1, 2)


_P1, _P2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9)


class PlaceMemory:
    """Vectorized episodic place-novelty counts (ball masked). One table shared by all siblings, keyed by
    (sibling, home-epoch, view); epochs advance when a sibling moves to a new home."""

    def __init__(self, n_envs: int, bits: int = 22):
        self.size = 1 << bits
        self.counts = np.zeros(self.size, np.float32)
        self.epoch = np.zeros(n_envs, np.uint64)
        self.pos = np.zeros((n_envs, 2), np.int64)   # path integration: position relative to where this home began
        self.food = [set() for _ in range(n_envs)]    # remembered food positions (same coordinates)
        self._w = None  # per-cell random odd multipliers, sized on first use (any view size)

    def keys(self, views: np.ndarray, env_idx: np.ndarray, mask_ball: bool = True) -> np.ndarray:
        """views (M, 25) ints 0..3, env_idx (M,) -> table indices."""
        place = (np.where(views == BALL, 0, views) if mask_ball else views).astype(np.uint64) + np.uint64(1)
        if self._w is None or len(self._w) != views.shape[-1]:
            self._w = np.random.default_rng(7).integers(1, 2**63, size=views.shape[-1], dtype=np.uint64) | np.uint64(1)
        with np.errstate(over="ignore"):
            k = (place * self._w).sum(-1)
        with np.errstate(over="ignore"):
            k = (k ^ (env_idx.astype(np.uint64) * _P1) ^ (self.epoch[env_idx] * _P2)) * _P1
        return (k >> np.uint64(64 - int(np.log2(self.size)))).astype(np.int64)

    def visit(self, views, env_idx, mask_ball=True):
        np.add.at(self.counts, self.keys(views, env_idx, mask_ball), 1.0)

    def novelty(self, views, env_idx, mask_ball=True):
        return 1.0 / np.sqrt(1.0 + self.counts[self.keys(views, env_idx, mask_ball)])

    def new_home(self, mask):
        self.epoch[mask] += np.uint64(1)
        self.pos[mask] = 0
        for b in np.nonzero(mask)[0]:
            self.food[b] = set()

    def see_food(self, views, env_idx):
        """Update food memory from the current views (B, v, v): food seen is remembered, cells seen empty are forgotten."""
        v = views.shape[-1]; r = v // 2
        for b, e in enumerate(env_idx):
            y0, x0 = self.pos[e] - r
            mem = self.food[e]
            if mem:   # forget remembered food that is in view but no longer there
                for p in [p for p in mem if 0 <= p[0] - y0 < v and 0 <= p[1] - x0 < v]:
                    if views[b, p[0] - y0, p[1] - x0] != FOOD:
                        mem.discard(p)
            for dy, dx in zip(*np.nonzero(views[b] == FOOD)):
                mem.add((int(y0 + dy), int(x0 + dx)))

    def food_pull(self, pos, env_idx):
        """1 / (1 + distance to the nearest remembered food), 0 when none is remembered. pos (M, 2), env_idx (M,)"""
        out = np.zeros(len(pos), np.float32)
        for e in np.unique(env_idx):
            if not self.food[e]:
                continue
            sel = env_idx == e
            f = np.array(list(self.food[e]))
            d = np.abs(pos[sel][:, None, :] - f[None]).sum(-1).min(-1)
            out[sel] = 1.0 / (1.0 + d)
        return out

    # --- innate path integration (grid cells): Ultron knows its own moves and feels its bumps ---
    def move(self, actions, bumped):
        self.pos += ACTIONS[np.asarray(actions)] * (~np.asarray(bumped, bool))[:, None]

    def _pos_view(self, pos):
        return (pos + (1 << 20)).astype(np.int64)   # 2 "cells" encode the place: (x, y)

    def neighbor_novelty(self, env_idx):
        """felt familiarity of the spots one step away (stay, up, down, left, right): (n, 5)"""
        env_idx = np.asarray(env_idx)
        pos = self.pos[env_idx][:, None, :] + ACTIONS[None]                          # (n, 5, 2)
        e = np.repeat(env_idx, N_ACTIONS)
        return self.novelty_pos(pos.reshape(-1, 2), e).reshape(-1, N_ACTIONS)

    def visit_pos(self, env_idx):
        np.add.at(self.counts, self.keys(self._pos_view(self.pos[env_idx]), env_idx, False), 1.0)

    def novelty_pos(self, pos, env_idx):
        return 1.0 / np.sqrt(1.0 + self.counts[self.keys(self._pos_view(pos), env_idx, False)])


class Habit(torch.nn.Module):
    """System 1: a tiny network mapping the raw percept to an action, trained by *supervised imitation* of the
    planner (System 2). Not RL: the target is simply "what did deliberation choose here"."""

    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(in_dim, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, N_ACTIONS))

    def forward(self, x):
        return self.net(x)


class Planner:
    def __init__(self, cfg, n_envs: int, seed: int = 0):
        self.cfg = cfg
        self.B = n_envs
        self.places = PlaceMemory(n_envs)
        self.rng = np.random.default_rng(seed)

    _near = None

    def reset(self, n_envs):
        self.B = n_envs
        self.places = PlaceMemory(n_envs)

    @torch.no_grad()
    def act(self, cortex, h: torch.Tensor, energy: np.ndarray, reflex_bias: np.ndarray | None = None,
            env_idx: np.ndarray | None = None):
        c = self.cfg
        B, A, K, H = h.shape[0], N_ACTIONS, c.plan_k, c.plan_horizon
        N = A * K
        first = np.repeat(np.arange(A), K)                                        # (N,)
        # common random numbers: every first action is followed by the *same* K continuations, so the comparison
        # between first actions is not blurred by the luck of each one's random draws
        cont = np.broadcast_to(self.rng.integers(A, size=(B, 1, K, H - 1)), (B, A, K, H - 1)).reshape(B, N, H - 1)
        seqs = np.concatenate([np.broadcast_to(first, (B, N))[..., None], cont], -1)   # (B, N, H)
        seqs = torch.from_numpy(seqs.reshape(B * N, H))
        env_idx = np.repeat(np.arange(B) if env_idx is None else np.asarray(env_idx), N)
        hh = h.repeat_interleave(N, 0)
        hunger = torch.from_numpy(np.clip((0.9 - energy) / 0.9, 0, 1)).float().repeat_interleave(N)
        score = torch.zeros(B * N)
        disc = 1.0
        if c.path_integration:
            pos = np.repeat(self.places.pos[env_idx[::N]], N, 0)
        for k in range(H):
            a = seqs[:, k]
            pred = cortex.predict(hh, a)
            grid, body = pred[0], pred[1]
            p = cell_softmax(grid)                                               # (M, 25, 4)
            p_ate, p_bump = body[:, 2].sigmoid(), body[:, 1].sigmoid()
            if c.mask_ball:
                static = p[..., :BALL]
                static = static / static.sum(-1, keepdim=True).clamp(min=1e-6)
                ent = -(static * static.clamp(min=1e-6).log()).sum(-1)             # (M, 25)
                info = (ent * (1 - p[..., BALL])).sum(-1) / grid.shape[1]
            else:
                info = -(p * p.clamp(min=1e-6).log()).sum((-1, -2)) / grid.shape[1]
            if c.w_food_sight:
                if getattr(self, "_near", None) is None or self._near.numel() != grid.shape[1]:
                    v = int(round(grid.shape[1] ** 0.5)); ar = torch.arange(v) - v // 2
                    self._near = 1.0 / (1.0 + ar.abs()[:, None] + ar.abs()[None, :]).flatten().float()
                score += disc * c.w_food_sight * hunger * (p[..., FOOD] * self._near).sum(-1)
            if c.path_integration:
                moves = (p_bump < 0.5).numpy()[:, None] * ACTIONS[a.numpy()]
                pos = pos + moves
                nov = torch.from_numpy(self.places.novelty_pos(pos, env_idx)).float()
                if c.w_food_memory:
                    score += disc * c.w_food_memory * hunger * torch.from_numpy(self.places.food_pull(pos, env_idx))
            else:
                nov = torch.from_numpy(self.places.novelty(p.argmax(-1).numpy(), env_idx, c.mask_ball))
            score += disc * (c.w_food * hunger * p_ate - c.w_pain * p_bump + c.w_novelty * nov + c.w_info * info)
            disc *= c.plan_gamma
            if k < H - 1:
                f, s = cortex.imagine_percept(pred, a)
                hh = cortex.step(cortex.encode(f, s), hh)
        score = score.view(B, A, K).max(-1).values                                # best continuation per first action
        if reflex_bias is not None:
            score = score + torch.from_numpy(reflex_bias) * c.reflex_scale
        probs = torch.softmax(score / c.plan_temp, -1)
        return torch.multinomial(probs, 1).squeeze(-1).numpy(), score
