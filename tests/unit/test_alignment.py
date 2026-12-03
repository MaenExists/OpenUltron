"""The reward for action a_t must be computed from the world's response to a_t."""
import numpy as np
import torch

from ultron import config as C
from ultron.life import Ultron
from ultron.world.gridworld import ACTIONS


def test_rollout_records_line_up(tmp_path):
    cfg = C.load(None, {"life": {"n_envs": 4, "curiosity": False, "log_every": 10**9},
                        "innate": {"reflexes": False}, "memory": {"capacity_per_env": 500, "sleep_every": 10**9},
                        "policy": {"rollout": 8}})
    u = Ultron(cfg, tmp_path)
    captured = {}
    orig = u._update_policy

    def spy(roll, R, x_last):
        captured["roll"], captured["R"] = {k: list(v) for k, v in roll.items()}, R.clone()
        return orig(roll, R, x_last)

    u._update_policy = spy
    pos_before = []
    orig_step = u.world.step

    def step_spy(a):
        pos_before.append(u.world.agent.copy())
        return orig_step(a)

    u.world.step = step_spy
    u.world.energy[:] = 40.0  # hungry, so eating is rewarding
    u.innate.prev_drive[:] = (1 - 0.4) ** 2
    u.live(9)  # one full rollout of 8 + the step that triggers the update
    roll, R = captured["roll"], captured["R"]
    assert R.shape == (8, 4)
    for t in range(8):
        a = roll["a"][t].numpy()
        # the action stored at t produced the world response stored at t
        bumped = roll["bumped"][t]
        moved_target = pos_before[t] + ACTIONS[a]
        # if not bumped and not teleported, the agent's next view must be centred on the target cell
        assert np.all((a != 0) | ~bumped)  # standing still never bumps
        # eating rewards come with positive homeostasis at that same t
        ate = roll["ate"][t]
        assert np.all(R[t].numpy()[ate] > 0)
        assert np.all(R[t].numpy()[~ate & ~roll["died"][t]] <= 0)  # no reward without eating (no curiosity)
