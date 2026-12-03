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

## 2026-12-04 — Experiments e1, e2: does curiosity help?

Milestone evaluations run on fresh maps never seen before. Coverage = share of the map visited in 200 steps.

**e1 (innate core v1)**, 20k steps per sibling:
| | Random | No curiosity | Curiosity v1 |
|---|---|---|---|
| Coverage | 43% | 52% | **21%** |
| Faints / 1k | 7.0 | 4.8 | 8.6 |
| Meals / 1k | 11.8 | 19.8 | 5.3 |

Finding: curiosity v1 *hurt*. Watching it showed Ultron fixated on the ball, the least predictable thing around
(a natural "noisy TV"), bumping into it up to 539 times per 1k steps and starving. Causes: novelty was hashed over
views *including* the moving ball, the learning-progress weight was too high, and curiosity outweighed hunger.

**Innate core v2**: hunger gates curiosity (no curiosity below 25% energy, full above 60%), bump "pain",
fainting penalty ×5, **episodic place novelty** (ball masked, counts reset on each new home, modulated by lifelong
novelty), progress weight 10 → 2.

**e2 (innate core v2)**:
| | Random | No curiosity 15k | No curiosity 30k | Curiosity 15k | Curiosity 30k |
|---|---|---|---|---|---|
| Coverage | 43% | 51% | 39% | 53% | **54%** |
| Faints / 1k | 7.0 | 4.3 | 6.1 | 3.6 | 4.2 |
| Meals / 1k | 11.8 | 21.1 | 15.5 | 23.9 | 21.7 |

Finding: curiosity v2 helps, and stays stable while the no-curiosity baseline degrades over time. Its exploration
advantage over random is real but modest (+11 points of coverage).

**Diagnosis: the cortex never learned the ball.** p(ball) at the true ball cell ≈ 1.2%, the same as the base rate.
The whole view is squeezed through one 64-d CLS vector, which loses small moving details. Fixes (flags):
`cortex.spatial` (keep 8 dims per view cell in the latent) and `cortex.salience_weight` (changed cells weigh more in
the prediction loss: innate attention to motion).

**e3 (running)**: spatial latent + salience weighting + new home every 500 steps (more exploration practice),
with and without Phase 5 imagination.

## 2026-12-04 — e3 and the policy-learning investigation

**e3** (spatial latent + salience loss + new home every 500 steps), 15k steps: coverage 52%, faints 3.7, meals 23.3,
the same as e2. The imagination arm was *worse* (coverage 41%, 328 bumps/1k): dreaming through an inaccurate
reward model teaches the wrong things. Imagination is parked until the cortex and reward model are better.

**Key discovery: the learned policy had learned almost nothing.**
| e3 brain | Coverage | Faints/1k | Bumps/1k |
|---|---|---|---|
| sampled actions + reflexes (normal) | 52% | 2.9 | 39 |
| sampled, reflexes off | 50% | 6.3 | 205 |
| greedy (most likely action) | **5%** | 6.5 | 1 |

The policy only learned "don't stand still"; its action probabilities barely depended on the state. All competence
came from random sampling plus the hand-coded reflexes.

**Sanity tests** (no curiosity, no reflexes, hunger only: can it learn to walk to visible food?)
| Test | Meals/1k after ~12k steps | Learns? |
|---|---|---|
| Standalone A2C on raw one-hot view (42 s) | 34–39 | yes |
| Same, 4× entropy bonus | 35–39 | yes (entropy isn't the problem) |
| Same, lr 2e-3 | 26, unstable | worse |
| Ultron, policy on cortex [h, z] only (split actor/critic) | 9 | **no** |
| Ultron, policy on [h, z] + raw percept | 10.5 | **no** |
| Ultron, policy on raw percept only | **42** | **yes** |

Bugs and lessons:
1. A shared actor/critic body let the big value-error gradients swamp the policy gradient under joint
   clipping. Fixed: separate actor and critic networks, clipped separately.
2. Feeding drifting cortex features (192 dense dims) alongside the raw percept into one layer stopped learning
   entirely. The fix being tested: a **two-stream actor**, where the senses drive behaviour and the cortex enters
   through a learned gate that starts small.
3. A reward/action alignment test was added (`tests/unit/test_alignment.py`), and it passes.
