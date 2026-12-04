"""Episodic memory: a per-sibling ring buffer of lived experience, used for learning and sleep.

Stores compact raw percepts (not tensors) plus the recurrent state the cortex had at each step,
so a remembered sequence can be replayed starting from the right "state of mind".
"""
from __future__ import annotations

import numpy as np
import torch


class EpisodicMemory:
    def __init__(self, n_envs: int, capacity: int, view_cells: int, body_dim: int, hidden: int, seed: int = 0,
                 text_len: int = 0):
        self.B, self.C = n_envs, capacity
        self.text_len = text_len
        self.utter = np.zeros((n_envs, capacity, max(text_len, 1)), np.uint8)
        self.view = np.zeros((n_envs, capacity, view_cells), np.int8)
        self.gsal = np.zeros((n_envs, capacity, view_cells), np.uint8)
        self.body = np.zeros((n_envs, capacity, body_dim), np.float16)
        self.bsal = np.zeros((n_envs, capacity, 1), np.uint8)
        self.action = np.zeros((n_envs, capacity), np.int8)
        self.reset = np.zeros((n_envs, capacity), bool)       # obs at this step follows a teleport
        self.h = np.zeros((n_envs, capacity, hidden), np.float16)  # cortex state *before* this obs
        self.err = np.ones((n_envs, capacity), np.float16)    # last known prediction error (priority)
        self.rew = np.zeros((n_envs, capacity), np.float16)   # innate reward felt after this step's action
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.view, self.gsal, self.body, self.bsal, self.action, self.reset, self.h, self.err, self.rew, self.utter))

    def add(self, view, gsal, body, bsal, action, reset, h_prev, err=None, utter=None):
        p = self.ptr
        if utter is not None:
            self.utter[:, p] = utter
        self.view[:, p] = view.reshape(self.B, -1)
        self.gsal[:, p] = gsal
        self.body[:, p] = body
        self.bsal[:, p] = bsal
        self.action[:, p] = action
        self.reset[:, p] = reset
        self.h[:, p] = h_prev
        if err is not None:
            self.err[:, p] = err
        self.ptr = (p + 1) % self.C
        self.size = min(self.size + 1, self.C)

    def set_error(self, idx_back: int, err):
        """Write the prediction error for the transition that started `idx_back` steps ago."""
        self.err[:, (self.ptr - idx_back) % self.C] = err

    def sample(self, batch: int, T: int, recent: int | None = None, prioritized: bool = False):
        """Sequences of T+1 consecutive steps. Returns dict of torch tensors (batch, T+1, ...)."""
        avail = self.size - (T + 1)
        if avail <= 0:
            return None
        lo = 0 if recent is None else max(0, avail - recent)
        if prioritized:
            # one vectorized draw over all (sibling, start) pairs, proportional to stored error
            offs = np.arange(lo, avail)
            starts_abs = (self.ptr - self.size + offs) % self.C
            pri = self.err[:, starts_abs].astype(np.float64).ravel() + 1e-3
            flat = self.rng.choice(pri.size, size=batch, p=pri / pri.sum())
            envs, off = flat // len(offs), offs[flat % len(offs)]
        else:
            envs = self.rng.integers(self.B, size=batch)
            off = self.rng.integers(lo, avail, size=batch)
        start = (self.ptr - self.size + off) % self.C
        idx = (start[:, None] + np.arange(T + 1)[None]) % self.C
        e = envs[:, None]
        out = {
            "view": torch.from_numpy(self.view[e, idx].astype(np.int64)),
            "gsal": torch.from_numpy(self.gsal[e, idx].astype(np.float32)),
            "body": torch.from_numpy(self.body[e, idx].astype(np.float32)),
            "bsal": torch.from_numpy(self.bsal[e, idx].astype(np.float32)),
            "action": torch.from_numpy(self.action[e, idx].astype(np.int64)),
            "reset": torch.from_numpy(self.reset[e, idx]),
            "utter": torch.from_numpy(self.utter[e, idx].astype(np.int64)),
            "rew": torch.from_numpy(self.rew[e, idx].astype(np.float32)),
            "h0": torch.from_numpy(self.h[envs, start].astype(np.float32)),
            "envs": envs, "idx": idx,
        }
        return out

    ARRAYS = ("view", "gsal", "body", "bsal", "action", "reset", "h", "err", "rew", "utter")

    def state_dict(self):
        """Only the filled part, as tensors: torch.save streams tensors to disk, whereas pickling full-capacity
        numpy arrays copied the whole (mostly empty) memory into RAM at every checkpoint."""
        n = self.size
        out = {k: torch.from_numpy(np.ascontiguousarray(getattr(self, k)[:, :n])) for k in self.ARRAYS}
        out.update(ptr=self.ptr, size=self.size)
        return out

    def load_state_dict(self, s):
        self.ptr, self.size = int(s["ptr"]), int(s["size"])
        for k in self.ARRAYS:
            if k not in s:
                continue
            v = s[k].numpy() if torch.is_tensor(s[k]) else np.asarray(s[k])
            arr = getattr(self, k)
            if v.shape[1] == arr.shape[1]:            # old checkpoints: full capacity
                setattr(self, k, v.astype(arr.dtype, copy=False))
            else:
                arr[:, : v.shape[1]] = v
