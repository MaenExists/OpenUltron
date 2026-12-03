# OpenUltron — Build Journal

A running record of what was built, measured and decided. Newest entries at the bottom.

## 2026-12-04 — Phase 0 + Phase 1: foundations and World v0

**Built**
- Project skeleton, config system (dataclasses + YAML/CLI overrides), Python 3.12 venv, CPU PyTorch 2.15.
- `ultron/world/gridworld.py`: vectorized 12×12 world with random connected walls, 4 food items
  (respawn at random = unpredictable), a bouncing ball (deterministic, needs memory of velocity),
  energy/hunger, fainting + respawn, and periodic relocation to a new map.
- `ultron/persistence.py`: atomic checkpoints and a memory guard (stops cleanly before the OS runs out of RAM).
- `ultron/eval/milestones.py`: exploration (coverage of a fresh map in 200 steps, no hunger) and
  survival (deaths/meals per 1000 steps on fresh maps).

**Phase 1 evaluation**
| Check | Result |
|---|---|
| Unit tests (world invariants, eating, death, determinism, speed) | 6/6 pass |
| World speed | 28k env-steps/s (16 envs), 90k (64 envs). The world is never the bottleneck |
| CPU matmul peak | ~37 GFLOPS (2 cores) |
| Random agent: coverage in 200 steps | **43%** |
| Random agent: deaths / meals / bumps per 1k steps | **7.0 / 11.8 / 153** |

Verdict: the world is correct, fast, and hard enough. A random agent starves often; a competent one needs ~33 meals/1k
just to break even (30 energy per meal, 1 energy per step).

## 2026-12-04 — Phases 2–4: senses, innate core, cortex, memory, lifelong loop (first build)

**Built**: IPS (grid + body adapters, innate egomotion-compensated motion/novelty salience), Innate Core
(novelty, learning progress vs an older snapshot of itself, surprise, homeostasis, boredom, fading reflexes),
Cortex (token transformer → GRU → next-percept prediction, 205k params), Policy (A2C, 42k params),
Episodic memory (ring buffer with stored recurrent state, prioritized sleep replay), wake/sleep life loop.

**Performance work**
- First loop: 670 env-steps/s. Profile: world-model update 367 ms each, sensing ran two cortices per step.
- Fixes: curiosity computed in one batched pass per rollout (the old self only runs then), inference mode for
  acting, 32 siblings. Result: **~1,250 env-steps/s**.
- Bug fixes: rollout/reward misalignment across `live()` calls; old-self snapshot was so stale that
  "progress" measured improvement over the random initial brain (snapshot every 25 updates now);
  curiosity normalised by typical error so it can actually dry up (enables boredom).
