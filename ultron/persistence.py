"""Checkpointing: Ultron's whole life state survives restarts.

Writes atomically (tmp file + rename) so a crash mid-save never corrupts the last good state.
"""
from __future__ import annotations

import os
from pathlib import Path

import psutil
import torch


def save(path: str | Path, state: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load(path: str | Path) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


class MemoryGuard:
    """Stops the run cleanly before the machine runs out of RAM."""

    def __init__(self, min_free_mb: int):
        self.min_free_mb = min_free_mb
        self.proc = psutil.Process()

    def free_mb(self) -> float:
        return psutil.virtual_memory().available / 2**20

    def rss_mb(self) -> float:
        return self.proc.memory_info().rss / 2**20

    def ok(self) -> bool:
        return self.free_mb() > self.min_free_mb
