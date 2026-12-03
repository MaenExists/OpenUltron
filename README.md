# OpenUltron

**Ultron** is a baby AGI experiment: an agent that learns from its own experience, keeps learning for its whole life,
and *seeks* because of hand-coded innate drives. It is not a next-token predictor.

See `PLAN.md` for the design and `JOURNAL.md` for every experiment, number and decision so far.

## What's inside

| Part | Module | Role |
|---|---|---|
| World | `ultron/world/gridworld.py` | Partially observed gridworld: walls, food, bouncing ball, hunger, fainting, new homes, optional caregiver who names things |
| Senses (IPS) | `ultron/ips/percept.py` | Raw signals → tokens with innate salience (egomotion-compensated motion detector). Adapters: vision grid, body, text bytes |
| Innate core | `ultron/innate/core.py` | Hand-coded, never trained: place novelty, learning progress, surprise, homeostasis, hunger-gated curiosity, pain, boredom, fading reflexes |
| Cortex | `ultron/cortex/world_model.py` | Token transformer → GRU → predicts the next percept (vision, body, heard words). Learned from random weights, online |
| Memory | `ultron/memory/replay.py` | Episodic ring buffer with stored mind-state; prioritized replay during sleep |
| Policy | `ultron/policy/actor_critic.py` | Two-stream actor (senses + gated cortex) with a separate critic, A2C |
| Life | `ultron/life.py` | The lifelong wake/sleep loop; checkpoints; memory guard |
| Milestones | `ultron/eval/milestones.py` | Exploration and survival tests on never-seen maps |

## Run

```bash
python -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu && .venv/bin/pip install numpy pyyaml psutil pytest

# best configuration so far (e4); resumes automatically if the run directory exists
.venv/bin/python scripts/run.py --run runs/my_ultron --steps 60000 \
  world.relocate_every=500 cortex.spatial=8 cortex.salience_weight=4.0 innate.reflex_halflife=20000

.venv/bin/python scripts/report.py runs/my_ultron      # milestone table
.venv/bin/python scripts/probe.py runs/my_ultron       # learned vs reflex competence
.venv/bin/python scripts/watch.py runs/my_ultron       # watch it live in the terminal
.venv/bin/python scripts/bench.py                      # speed/memory of brain sizes on this machine
.venv/bin/python -m pytest -q                          # tests
```

Any config field can be overridden as `section.key=value` (see `ultron/config.py`).
