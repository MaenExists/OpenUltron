"""Developmental milestone measurements.

All evaluations run on *fresh* maps the agent has never seen (separate seed), so they test
general skill rather than memorised layouts.

An agent is anything with:
    reset(n_envs)                      -> clear internal state
    act(obs, info_prev) -> np.ndarray  -> actions (B,)
"""
from __future__ import annotations

import copy

import numpy as np

from ultron.world.gridworld import GridWorld, N_ACTIONS


class RandomAgent:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, n):
        self.n = n

    def act(self, obs, info=None):
        return self.rng.integers(N_ACTIONS, size=self.n)


def exploration(agent, world_cfg, n_envs=32, steps=200, seed=12345) -> dict:
    """Fraction of a fresh map's free cells visited within `steps` steps (no relocation, no hunger)."""
    cfg = copy.deepcopy(world_cfg)
    cfg.relocate_every = 0
    cfg.energy_decay = 0.0  # no fainting/teleporting during the exploration test
    w = GridWorld(cfg, n_envs, seed=seed)
    obs = w.reset()
    agent.reset(n_envs)
    visited = [set([tuple(w.agent[b])]) for b in range(n_envs)]
    curve = []
    info = None
    for t in range(steps):
        obs, info = w.step(agent.act(obs, info))
        for b in range(n_envs):
            visited[b].add(tuple(w.agent[b]))
        if (t + 1) % 25 == 0:
            curve.append(float(np.mean([len(visited[b]) / w.free_cells(b) for b in range(n_envs)])))
    return {"coverage": curve[-1], "coverage_curve": curve}


def survival(agent, world_cfg, n_envs=32, steps=2000, seed=777) -> dict:
    """Deaths and meals per 1000 steps in an ongoing life on fresh maps."""
    cfg = copy.deepcopy(world_cfg)
    w = GridWorld(cfg, n_envs, seed=seed)
    obs = w.reset()
    agent.reset(n_envs)
    deaths = meals = bumps = 0
    energy = []
    info = None
    for _ in range(steps):
        obs, info = w.step(agent.act(obs, info))
        deaths += int(info["died"].sum())
        meals += int(info["ate"].sum())
        bumps += int(info["bumped"].sum())
        energy.append(float(obs["energy"].mean()))
    k = 1000.0 / (n_envs * steps)
    return {"deaths_per_1k": deaths * k, "meals_per_1k": meals * k,
            "bumps_per_1k": bumps * k, "mean_energy": float(np.mean(energy))}


def evaluate(agent, world_cfg, n_envs: int = 32, survival_steps: int = 2000) -> dict:
    out = {}
    # exploration time scales with map area (200 steps on the standard 12x12 world)
    steps = int(round(200 * (world_cfg.size / 12) ** 2))
    out.update(exploration(agent, world_cfg, n_envs=n_envs, steps=steps))
    out.update(survival(agent, world_cfg, n_envs=n_envs, steps=survival_steps))
    return out
