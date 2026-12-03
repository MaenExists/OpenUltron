"""Policy ("basal ganglia"): chooses actions from the cortex's state of mind.

An actor-critic over [h_t, z_t] (detached: the policy reads the world model, it doesn't shape it).
Innate reflexes enter as an additive logit bias, so learning can overrule them.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultron.world.gridworld import N_ACTIONS


class ActorCritic(nn.Module):
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        # Separate actor and critic: a shared body let the large value-error gradients drown the policy signal.
        self.body = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.vbody = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, N_ACTIONS)
        self.v = nn.Linear(hidden, 1)
        nn.init.zeros_(self.pi.weight)
        nn.init.zeros_(self.pi.bias)

    def forward(self, x, bias=None):
        logits = self.pi(self.body(x))
        if bias is not None:
            logits = logits + bias
        return logits, self.v(self.vbody(x)).squeeze(-1)


def gae(rewards, values, last_value, gamma, lam):
    """rewards, values: (T, B). Continuing task (lifelong): no terminals."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(last_value)
    for t in reversed(range(T)):
        nv = last_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * nv - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values


def a2c_loss(model, x, bias, actions, adv, returns, ent_w, value_coef):
    logits, v = model(x, bias)
    logp = F.log_softmax(logits, -1)
    p = logp.exp()
    ent = -(p * logp).sum(-1)
    lp_a = logp.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    pg = -(lp_a * adv).mean()
    vl = F.mse_loss(v, returns)
    el = -(ent * ent_w).mean()
    return pg + value_coef * vl + el, {"pg": pg.item(), "v": vl.item(), "entropy": ent.mean().item()}
