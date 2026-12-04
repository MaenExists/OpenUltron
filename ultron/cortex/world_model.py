"""Cortex: Ultron's world model. Learned from random weights, online, for its whole life.

  percept tokens --(per-modality projection + position + salience)--> transformer --> z_t
  z_t --GRU--> h_t                       (recurrent state: memory of what it has seen)
  [h_t, a_t] --head--> prediction of the next percept

It predicts what it will *sense* next. Its prediction error is both its learning signal and
the raw material for the innate curiosity drive.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultron.world.gridworld import N_ACTIONS, N_CELL_TYPES


class PerceptEncoder(nn.Module):
    def __init__(self, specs: dict[str, tuple[int, int]], d: int, heads: int, layers: int, ff: int, spatial: int = 0):
        super().__init__()
        self.spatial = spatial
        if spatial:
            n_grid = specs["grid"][1]
            self.spatial_proj = nn.Linear(d, spatial)
            self.mix = nn.Sequential(nn.Linear(d + n_grid * spatial, d), nn.GELU(), nn.Linear(d, d))
        self.names = list(specs)
        self.proj = nn.ModuleDict({k: nn.Linear(f, d) for k, (f, n) in specs.items()})
        self.pos = nn.ParameterDict({k: nn.Parameter(torch.randn(n, d) * 0.02) for k, (f, n) in specs.items()})
        self.modality = nn.ParameterDict({k: nn.Parameter(torch.randn(d) * 0.02) for k in specs})
        self.sal = nn.Parameter(torch.randn(d) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, feats: dict[str, torch.Tensor], sal: dict[str, torch.Tensor]) -> torch.Tensor:
        """feats[k]: (M, N_k, F_k), sal[k]: (M, N_k) -> z: (M, d)"""
        toks = []
        for k in self.names:
            t = self.proj[k](feats[k]) + self.pos[k] + self.modality[k] + sal[k].unsqueeze(-1) * self.sal
            toks.append(t)
        x = torch.cat([self.cls.expand(toks[0].shape[0], -1, -1)] + toks, dim=1)
        x = self.tf(x)
        if self.spatial:
            n_grid = feats["grid"].shape[1]
            grid_out = self.spatial_proj(x[:, 1:1 + n_grid]).flatten(1)   # grid tokens come first
            return self.norm(x[:, 0] + self.mix(torch.cat([x[:, 0], grid_out], -1)))
        return self.norm(x[:, 0])


class Cortex(nn.Module):
    def __init__(self, specs, cfg):
        super().__init__()
        self.cfg = cfg
        self.view_cells = specs["grid"][1]
        self.text_len = specs["text"][1] if "text" in specs else 0
        self.enc = PerceptEncoder(specs, cfg.d, cfg.heads, cfg.layers, cfg.ff, spatial=cfg.spatial)
        self.gru = nn.GRUCell(cfg.d, cfg.hidden)
        self.head = nn.Sequential(
            nn.Linear(cfg.hidden + N_ACTIONS, 256), nn.GELU(),
            nn.Linear(256, self.view_cells * N_CELL_TYPES + 3 + self.text_len * 256),
        )
        # Phase 5 (imagination): predict the next *latent* percept and the felt reward,
        # so Ultron can roll its mind forward without sensing.
        self.prior = nn.Sequential(nn.Linear(cfg.hidden + N_ACTIONS, 256), nn.GELU(), nn.Linear(256, cfg.d))
        self.reward = nn.Sequential(nn.Linear(cfg.hidden + N_ACTIONS, 128), nn.GELU(), nn.Linear(128, 1))

    # ------------------------------------------------------------------ core
    def encode(self, feats, sal):
        return self.enc(feats, sal)

    def step(self, z, h):
        return self.gru(z, h)

    def predict(self, h, action):
        out = self.head(torch.cat([h, F.one_hot(action, N_ACTIONS).float()], -1))
        g = self.view_cells * N_CELL_TYPES
        grid = out[:, :g].view(-1, self.view_cells, N_CELL_TYPES)
        body = out[:, g:g + 3]
        text = out[:, g + 3:].view(-1, self.text_len, 256) if self.text_len else None
        return grid, body, text  # body: [energy, bumped_logit, ate_logit]; text: next heard bytes

    def imagine_step(self, h, action):
        ha = torch.cat([h, F.one_hot(action, N_ACTIONS).float()], -1)
        z_hat = self.prior(ha)
        r_hat = self.reward(ha).squeeze(-1)
        return z_hat, r_hat

    @staticmethod
    def error(pred, target, reduce=True, weight=None, event_weight=1.0):
        """Prediction error in nats per transition. target: (view_idx (M,N), body (M,8)).
        weight: optional (M,N) per-cell weights (innate attention)."""
        grid, body, text = pred
        view, tb = target[0], target[1]
        ce = F.cross_entropy(grid.transpose(1, 2), view, reduction="none")                  # (M,N)
        ce = (ce * weight).sum(1) if weight is not None else ce.sum(1)
        e = (body[:, 0] - tb[:, 0]) ** 2 * 10.0
        e = e + event_weight * F.binary_cross_entropy_with_logits(body[:, 1], tb[:, -2], reduction="none")
        e = e + event_weight * F.binary_cross_entropy_with_logits(body[:, 2], tb[:, -1], reduction="none")
        if text is not None and len(target) > 2:
            e = e + F.cross_entropy(text.transpose(1, 2), target[2], reduction="none").sum(1)
        tot = ce + e
        return tot.mean() if reduce else tot

    @property
    def state_dim(self) -> int:
        return self.cfg.hidden

    def init_hidden(self, n):
        return torch.zeros(n, self.state_dim)
