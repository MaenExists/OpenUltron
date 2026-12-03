"""Input Porting System (IPS): Ultron's senses.

Every raw signal goes through:  raw -> adapter -> normalize -> tokens -> Percept

A Percept holds a set of tokens per modality. Each token has a feature vector, a position id
and an innate salience score. The cortex has one small projection per modality and after that
treats all tokens the same, so adding a new sense means adding an adapter, not a new brain.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ultron.world.gridworld import ACTIONS, N_ACTIONS, N_CELL_TYPES


@dataclass
class Tokens:
    features: torch.Tensor   # (B, N, F) float
    pos: torch.Tensor        # (N,) long, position ids within the modality
    salience: torch.Tensor   # (B, N) float in [0, 1]


@dataclass
class Percept:
    modalities: dict[str, Tokens]

    @property
    def batch(self) -> int:
        return next(iter(self.modalities.values())).features.shape[0]


# --------------------------------------------------------------------------- adapters
class GridAdapter:
    """Egocentric symbolic view (B, v, v) of cell codes -> v*v tokens.

    Innate salience = a motion/novelty detector: a cell is salient if it differs from what was
    there last step after compensating for the agent's own movement (egomotion), or if it just
    came into view.
    """
    name = "grid"

    def __init__(self, view: int):
        self.v = view
        self.n_tokens = view * view
        self.feat_dim = N_CELL_TYPES
        self.pos = torch.arange(self.n_tokens)
        self.prev = None

    def reset(self, mask: np.ndarray | None = None):
        if mask is None or self.prev is None:
            self.prev = None
        else:
            self.prev[mask] = -1

    def __call__(self, view: np.ndarray, moved: np.ndarray | None) -> Tokens:
        B, v = view.shape[0], self.v
        feats = np.eye(N_CELL_TYPES, dtype=np.float32)[view.reshape(B, -1)]
        if self.prev is None:
            sal = np.ones((B, v * v), dtype=np.float32)
        else:
            shifted = np.full_like(self.prev, -1)
            d = ACTIONS[moved] if moved is not None else np.zeros((B, 2), dtype=np.int64)
            for b in range(B):
                dy, dx = d[b]
                # new view cell (y, x) corresponds to old view cell (y+dy, x+dx)
                ys, ye = max(0, -dy), v - max(0, dy)
                xs, xe = max(0, -dx), v - max(0, dx)
                shifted[b, ys:ye, xs:xe] = self.prev[b, ys + dy:ye + dy, xs + dx:xe + dx]
            sal = (shifted != view).reshape(B, -1).astype(np.float32)
        self.prev = view.copy()
        return Tokens(torch.from_numpy(feats), self.pos, torch.from_numpy(sal))


class ProprioAdapter:
    """Body sense: energy, last action, bumped, ate -> one token."""
    name = "body"

    def __init__(self):
        self.feat_dim = 1 + N_ACTIONS + 2
        self.n_tokens = 1
        self.pos = torch.zeros(1, dtype=torch.long)

    def __call__(self, energy: np.ndarray, last_action: np.ndarray, bumped: np.ndarray, ate: np.ndarray) -> Tokens:
        B = energy.shape[0]
        f = np.zeros((B, 1, self.feat_dim), dtype=np.float32)
        f[:, 0, 0] = energy
        f[np.arange(B), 0, 1 + last_action] = 1.0
        f[:, 0, -2] = bumped
        f[:, 0, -1] = ate
        sal = ((energy < 0.3) | (bumped > 0) | (ate > 0)).astype(np.float32)[:, None]
        return Tokens(torch.from_numpy(f), self.pos, torch.from_numpy(sal))


class TextAdapter:
    """Heard words as raw bytes (no pretrained tokenizer): one token per byte, one-hot over 256 values."""
    name = "text"

    def __init__(self, length: int):
        self.n_tokens = length
        self.feat_dim = 256
        self.pos = torch.arange(length)

    def __call__(self, utter: np.ndarray) -> Tokens:
        feats = np.eye(256, dtype=np.float32)[utter.astype(np.int64)]
        sal = (utter > 0).astype(np.float32)
        return Tokens(torch.from_numpy(feats), self.pos, torch.from_numpy(sal))


class IPS:
    """Turns raw world output into a Percept. Holds per-sibling sensory state."""

    def __init__(self, world_cfg, n_envs: int):
        self.grid = GridAdapter(world_cfg.view)
        self.body = ProprioAdapter()
        self.n_envs = n_envs
        self.specs = {self.grid.name: (self.grid.feat_dim, self.grid.n_tokens),
                      self.body.name: (self.body.feat_dim, self.body.n_tokens)}
        self.text = None
        if getattr(world_cfg, "caregiver", False):
            from ultron.world.gridworld import WORD_LEN
            self.text = TextAdapter(WORD_LEN)
            self.specs[self.text.name] = (self.text.feat_dim, self.text.n_tokens)

    def reset(self, mask=None):
        self.grid.reset(mask)

    def __call__(self, obs: dict, last_action: np.ndarray, info: dict | None) -> Percept:
        B = obs["view"].shape[0]
        zeros = np.zeros(B, dtype=bool)
        bumped = info["bumped"] if info else zeros
        ate = info["ate"] if info else zeros
        if info is not None:
            reset_mask = info["died"] | info["new_map"]
            if reset_mask.any():
                self.reset(reset_mask)
        moved = np.where(bumped, 0, last_action)
        mods = {
            self.grid.name: self.grid(obs["view"], moved),
            self.body.name: self.body(obs["energy"], last_action, bumped.astype(np.float32), ate.astype(np.float32)),
        }
        if self.text is not None:
            mods[self.text.name] = self.text(obs["utter"])
        return Percept(mods)

    @staticmethod
    def to_record(p: Percept) -> dict:
        """Compact numpy form for the replay memory."""
        return {k: (t.features.numpy(), t.salience.numpy()) for k, t in p.modalities.items()}
