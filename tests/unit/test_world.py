import time

import numpy as np

from ultron.config import WorldCfg
from ultron.world.gridworld import GridWorld, WALL, FOOD, BALL, EMPTY, N_ACTIONS


def make(n=8, **kw):
    w = GridWorld(WorldCfg(**kw), n_envs=n, seed=1)
    return w, w.reset()


def test_observation_shape_and_codes():
    w, obs = make()
    assert obs["view"].shape == (8, 5, 5)
    assert set(np.unique(obs["view"])) <= {EMPTY, WALL, FOOD, BALL}
    assert np.allclose(obs["energy"], 1.0)


def test_agent_never_in_wall_and_food_count_constant():
    w, _ = make()
    rng = np.random.default_rng(0)
    for _ in range(500):
        w.step(rng.integers(N_ACTIONS, size=w.B))
        assert np.all(w.grid[w._bidx, w.agent[:, 0], w.agent[:, 1]] != WALL)
        assert np.all((w.grid == FOOD).sum(axis=(1, 2)) == w.cfg.n_food)
        # ball never inside wall/food or on agent
        for i in range(w.cfg.n_balls):
            cells = w.grid[w._bidx, w.balls[:, i, 0], w.balls[:, i, 1]]
            assert np.all(cells == EMPTY)
            assert not np.any(np.all(w.balls[:, i] == w.agent, axis=1))


def test_energy_decays_and_death_respawns():
    w, _ = make(n=2, n_food=0, energy_max=10, relocate_every=0)
    died_any = False
    for _ in range(12):
        _, info = w.step(np.zeros(2, dtype=int))
        died_any |= info["died"].any()
    assert died_any
    assert np.all(w.energy > 0)


def test_eating_restores_energy():
    w, _ = make(n=1, relocate_every=0)
    w.energy[:] = 50
    # put food right of the agent
    y, x = w.agent[0]
    if w.grid[0, y, x + 1] == WALL:
        w.grid[0, y, x + 1] = EMPTY
    w.balls[0, :] = (-5, -5)  # remove ball from play for this test
    w.grid[0, y, x + 1] = FOOD
    _, info = w.step(np.array([4]))
    assert info["ate"][0]
    assert w.energy[0] == 50 - 1 + w.cfg.food_value


def test_ball_dynamics_deterministic():
    w1, _ = make(n=4, n_food=0)
    w2 = GridWorld(w1.cfg, 4, seed=99)
    w2.load_state_dict(w1.state_dict())
    for _ in range(50):
        w1.step(np.zeros(4, dtype=int))
        w2.step(np.zeros(4, dtype=int))
    assert np.array_equal(w1.balls, w2.balls)


def test_speed():
    w, _ = make(n=16)
    a = np.random.default_rng(0).integers(N_ACTIONS, size=(1000, 16))
    t = time.time()
    for i in range(1000):
        w.step(a[i])
    rate = 16_000 / (time.time() - t)
    assert rate > 5_000, rate  # loose: other experiments may share the CPU
