"""FastCortex: the same job as Cortex (predict the next percept), at a fraction of the compute.

The token transformer spent most of Ultron's compute mixing 26 tokens with attention. Here each modality's
tokens are flattened, so every cell keeps its own input weights and spatial detail is kept by construction,
then a small MLP makes z. A one-hot input times a linear layer *is* an embedding lookup, so this is the
cheapest possible percept encoder. It accepts soft (probability) inputs too, which lets the planner feed the
cortex its own predictions and roll its mind forward without a separate prior network.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultron.cortex.world_model import Cortex
from ultron.world.gridworld import N_ACTIONS, N_CELL_TYPES


class FastEncoder(nn.Module):
    def __init__(self, specs: dict[str, tuple[int, int]], d: int):
        super().__init__()
        self.names = list(specs)
        in_dim = sum(f * n + n for f, n in specs.values())  # features + salience per token
        self.net = nn.Sequential(nn.Linear(in_dim, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.LayerNorm(d))

    def forward(self, feats, sal):
        x = torch.cat([torch.cat([feats[k].flatten(1), sal[k]], -1) for k in self.names], -1)
        return self.net(x)


class FastCortex(Cortex):
    """Cortex with the transformer encoder swapped for FastEncoder. Same API."""

    def __init__(self, specs, cfg):
        nn.Module.__init__(self)
        self.cfg = cfg
        self.view_cells = specs["grid"][1]
        self.text_len = specs["text"][1] if "text" in specs else 0
        self.enc = FastEncoder(specs, cfg.d)
        self.gru = nn.GRUCell(cfg.d, cfg.hidden)
        self.head = nn.Sequential(
            nn.Linear(cfg.hidden + N_ACTIONS, 2 * cfg.hidden), nn.GELU(),
            nn.Linear(2 * cfg.hidden, self.view_cells * N_CELL_TYPES + 3 + self.text_len * 256),
        )
        self.prior = nn.Sequential(nn.Linear(cfg.hidden + N_ACTIONS, 256), nn.GELU(), nn.Linear(256, cfg.d))
        self.reward = nn.Sequential(nn.Linear(cfg.hidden + N_ACTIONS, 128), nn.GELU(), nn.Linear(128, 1))

    def imagine_percept(self, pred, action):
        """Turn a prediction into soft percept features, so it can be re-encoded (rolling the mind forward)."""
        grid, body, text = pred
        M = grid.shape[0]
        from ultron.policy.planner import cell_softmax
        g = cell_softmax(grid)
        b = torch.zeros(M, 1, 1 + N_ACTIONS + 2)
        b[:, 0, 0] = body[:, 0].clamp(0, 1)
        b[:, 0, 1:1 + N_ACTIONS] = F.one_hot(action, N_ACTIONS).float()
        b[:, 0, -2] = body[:, 1].sigmoid()
        b[:, 0, -1] = body[:, 2].sigmoid()
        feats = {"grid": g, "body": b}
        sal = {"grid": torch.zeros(M, self.view_cells), "body": torch.zeros(M, 1)}
        if self.text_len:
            feats["text"] = text.softmax(-1) if text is not None else torch.zeros(M, self.text_len, 256)
            sal["text"] = torch.zeros(M, self.text_len)
        return feats, sal
