# OpenUltron

**Ultron** is a baby AGI experiment: an agent that learns from its own experience, keeps learning for its whole life,
and *seeks* because of hand-coded innate drives. It is not a next-token predictor.

See `PLAN.md` for the design and `JOURNAL.md` for every experiment, number and decision so far.

## What's inside

| Part | Module | Role |
|---|---|---|
| World | `ultron/world/gridworld.py` | Partially observed gridworld: walls, food, bouncing ball, hunger, fainting, new homes, optional caregiver who names things |
| Real world | `ultron/world/realworld.py` | Live microphone (scrolling spectrogram) or webcam as the world; actions move a 5×5 gaze. Raw audio and frames stay in RAM |
| Senses (IPS) | `ultron/ips/percept.py` | Raw signals → tokens with innate salience (egomotion-compensated motion detector). Adapters: vision grid, body, text bytes |
| Innate core | `ultron/innate/core.py` | Hand-coded, never trained: place novelty, learning progress, surprise, homeostasis, hunger-gated curiosity, pain, boredom, fading reflexes |
| Cortex | `ultron/cortex/world_model.py` | Token transformer → GRU → predicts the next percept (vision, body, heard words). Learned from random weights, online |
| FastCortex | `ultron/cortex/fast.py` | The efficient cortex: flat MLP encoder, GRU + skip connection, action-conditional outputs, separate bodily-event head |
| Planner (no RL) | `ultron/policy/planner.py` | Chooses actions by imagining their outcomes with the cortex and scoring them with innate drives; innate path integration (grid cells) for place novelty |
| Memory | `ultron/memory/replay.py` | Episodic ring buffer with stored mind-state; prioritized replay during sleep |
| Policy (RL, legacy) | `ultron/policy/actor_critic.py` | Two-stream actor (senses + gated cortex) with a separate critic, A2C. Superseded by the planner |
| Life | `ultron/life.py` | The lifelong wake/sleep loop; checkpoints; memory guard |
| Milestones | `ultron/eval/milestones.py` | Exploration and survival tests on never-seen maps |

## Run

```bash
python -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu && .venv/bin/pip install numpy pyyaml psutil pytest

# best configuration (no RL, 38x less compute than the RL version); resumes if the run directory exists
.venv/bin/python scripts/run.py --run runs/my_ultron --steps 20000 \
  world.relocate_every=500 innate.reflex_halflife=20000 \
  cortex.kind=fast cortex.d=128 cortex.hidden=256 cortex.salience_weight=4.0 cortex.event_weight=10.0 \
  policy.mode=plan policy.path_integration=true policy.plan_k=1 policy.plan_horizon=1 policy.rollout=8 \
  policy.w_novelty=2.0 policy.w_food=5.0 policy.w_food_sight=3.0 policy.w_food_memory=3.0
# bigger worlds (24x24 up to 48x48, the edge of this laptop): add e.g.
#   world.size=48 world.n_food=64 world.n_balls=16 world.relocate_every=8000 policy.plan_k=3 policy.plan_horizon=2

# the real world: learn from live sound through the microphone
.venv/bin/python scripts/run.py --run runs/hearing --steps 30000 --no-eval \
  world.kind=real world.real_source=mic world.size=32 world.relocate_every=0 innate.reflexes=false \
  cortex.kind=fast cortex.d=128 cortex.hidden=256 policy.mode=plan policy.mask_ball=false \
  policy.path_integration=true policy.plan_k=1 policy.plan_horizon=1

.venv/bin/python scripts/c2c.py NAME [overrides]       # compute-to-competence: CPU-seconds until competent
scripts/stop.sh runs/my_ultron                         # stop a run safely

.venv/bin/python scripts/report.py runs/my_ultron      # milestone table
.venv/bin/python scripts/probe.py runs/my_ultron       # learned vs reflex competence
.venv/bin/python scripts/watch.py runs/my_ultron       # watch it live in the terminal
.venv/bin/python scripts/bench_plan.py                 # hardware ceiling: speed/RAM of brain and world sizes
.venv/bin/python -m pytest -q                          # tests
```

Any config field can be overridden as `section.key=value` (see `ultron/config.py`).
