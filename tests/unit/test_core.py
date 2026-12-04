import numpy as np
import torch

from ultron import config as C
from ultron.ips.percept import IPS
from ultron.life import Ultron
from ultron.memory.replay import EpisodicMemory
from ultron.world.gridworld import GridWorld


def test_ips_salience_compensates_egomotion():
    cfg = C.WorldCfg(n_balls=1, relocate_every=0)
    w = GridWorld(cfg, 1, seed=3)
    obs = w.reset()
    w.balls[0, 0] = (-9, -9)  # park ball off-map: static scene
    ips = IPS(cfg, 1)
    obs = w.observe()
    ips(obs, np.zeros(1, int), None)
    # standing still in a static world -> nothing salient
    obs, info = w.step(np.array([0]))
    p = ips(obs, np.array([0]), info)
    assert p.modalities["grid"].salience.sum() == 0
    # moving: only cells that newly entered the view may be salient (one row/col of 5)
    for a in (1, 2, 3, 4):
        obs, info = w.step(np.array([a]))
        p = ips(obs, np.array([a]), info)
        assert p.modalities["grid"].salience.sum() <= 5


def test_memory_sequences_are_contiguous():
    m = EpisodicMemory(2, 50, 25, 8, 4)
    for t in range(120):
        m.add(np.full((2, 25), t, np.int8), np.zeros((2, 25)), np.zeros((2, 8)), np.zeros((2, 1)),
              np.zeros(2), np.zeros(2, bool), np.zeros((2, 4)))
    b = m.sample(8, 5)
    v = b["view"][:, :, 0]
    assert torch.all(v[:, 1:] - v[:, :-1] == 1)
    assert v.min() >= 70  # only the last 50 steps are remembered


def test_checkpoint_resume_identical(tmp_path):
    over = {"life": {"n_envs": 4, "log_every": 50, "min_free_mb": 0}, "memory": {"capacity_per_env": 500, "sleep_every": 10**9}}
    cfg = C.load(None, over)
    u = Ultron(cfg, tmp_path / "a")
    u.live(100)
    u.save()
    u2 = Ultron(C.load(None, over), tmp_path / "a")
    assert u2.try_resume()
    assert u2.steps == 100
    for (k, p1), p2 in zip(u.brain.state_dict().items(), u2.brain.state_dict().values()):
        assert torch.equal(p1, p2), k
    assert np.array_equal(u.world.grid, u2.world.grid)
    u2.live(64)  # keeps living after resume
    assert u2.steps == 164


def test_food_memory_matches_world():
    """Path-integrated food memory, shifted by the start position, must name cells that really hold food."""
    import numpy as np
    from ultron.config import WorldCfg
    from ultron.policy.planner import PlaceMemory
    from ultron.world.gridworld import FOOD, GridWorld
    w = GridWorld(WorldCfg(size=16, n_food=8, relocate_every=0, energy_decay=0.0), 4, seed=3)
    obs = w.reset()
    pm = PlaceMemory(4)
    start = w.agent.copy()
    rng = np.random.default_rng(0)
    pm.see_food(obs["view"], np.arange(4))
    for _ in range(60):
        a = rng.integers(1, 5, size=4)
        obs, info = w.step(a)
        pm.move(a, info["bumped"])
        pm.see_food(obs["view"], np.arange(4))
    for b in range(4):
        for (y, x) in pm.food[b]:
            assert w.grid[b, start[b, 0] + y, start[b, 1] + x] == FOOD
