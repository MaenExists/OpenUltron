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

**Result: two-stream actor works.** Food-seeking with hunger only: 42.8 meals/1k at 12k steps (raw-only: 41.9).
The cortex gate shrank to ~0.01 on that task: the policy learned for itself that the cortex wasn't needed there.

## 2026-12-04 — e4: the full system works

Config: two-stream gated actor, split actor/critic, spatial latent, salience-weighted loss, new home every 500
steps, reflex half-life 20k steps. 60k steps per sibling, 32 siblings. Fresh-map evaluations:

| Steps | Arm | Coverage | Faints/1k | Meals/1k | Bumps/1k |
|---|---|---|---|---|---|
| — | random | 43% | 7.0 | 11.8 | 153 |
| 15k | no curiosity | 66% | 1.33 | 62.5 | 53 |
| 15k | curiosity | 70% | 2.16 | 55.1 | 81 |
| 30k | no curiosity | 78% | 0.13 | 104.0 | 17 |
| 30k | curiosity | 80% | 0.20 | 84.5 | 23 |
| 45k | no curiosity | 77% | 0.19 | 109.5 | 8 |
| 45k | curiosity | 81% | 0.08 | 91.6 | 13 |
| 60k | no curiosity | 78% | 0.08 | 129.9 | 4 |
| 60k | curiosity | **80%** | **0.06** | 95.6 | 13 |

**Is the competence learned? Yes** (`scripts/probe.py`, 60k brains):
| Brain | Mode | Coverage | Faints/1k | Meals/1k |
|---|---|---|---|---|
| no curiosity | sampled, reflexes off | 80% | 0.00 | 130 |
| no curiosity | greedy, reflexes off | 72% | 0.16 | 162 |
| curiosity | sampled, reflexes off | 78% | 0.03 | 99 |
| curiosity | greedy, reflexes off | 67% | 1.38 | 85 |
Switching reflexes off changes nothing: the instincts have been fully replaced by learned behaviour. Greedy coverage
went from 5% (e3) to 67–72%.

**Emergent development: the cortex gate opens with age.** In both arms the policy started on raw senses
(gate 0.1) and progressively recruited the world model and memory: by 50k the gate was 0.54 with curiosity and 0.44
without. The curious Ultron leans on its cortex more.

**Cortex at 60k:** 93% of next-step cells correct, 91% of *changing* cells. The ball is localized 9× above chance
(p(ball) at the true cell 0.20 vs 0.022 elsewhere; top-1 hit 20% vs 4% chance).

**Go/no-go verdict for v0:**
1. World model learns: ✅ (predicts the egomotion-shifted world at 93%; the ball is partially learned, which remains the hardest part)
2. Seeks/explores much better than random: ✅ (80% vs 43% coverage)
3. Keeps itself alive from innate drives alone: ✅ (0.06 faints/1k vs 7.0 random; 8× the meals)

Curiosity's edge in this world is now small for exploration (+2 points) and it costs some eating efficiency.
Hunger plus a new home every 500 steps already makes exploration pay. Curiosity's distinctive effect was
**recruiting the cortex** (gate 0.54 vs 0.44) and more stable early learning (e2).

## 2026-12-04 — Scaling to the hardware limit, Phase 7 (words)

**Benchmark** (`scripts/bench.py`, 32 siblings, 2 threads, nothing else running):
| Brain | Params | Env-steps/s | h per 1M steps/sibling | RSS |
|---|---|---|---|---|
| v0 (e4) | 0.41M | 1,076 | 8.3 | 605 MB |
| 2× world-model updates | 0.41M | 788 | 11.3 | 588 MB |
| Cortex M (d96, 3 layers, h192) | 0.75M | 561 | 15.8 | 485 MB |
| Cortex L (d128, 4 layers, h256) | 1.28M | 314 | 28.3 | 535 MB |
| Cortex XL (d192, 4 layers, h384) | 2.51M | 184 | 48.4 | 387 MB |
| 64 siblings | 0.41M | 1,318 | 13.5 | 588 MB |

**This machine is compute-bound, not RAM-bound**: even the XL brain fits in under 1 GB, but each doubling of the brain
halves throughput. The practical overnight ceiling is ~1–2.5M parameters. Beyond that, the next step is a GPU.

**e5: Cortex M + 2× world-model practice** (0.75M params) vs e4 at the same age:
| 15k steps | Coverage | Faints/1k | Meals/1k | Bumps/1k |
|---|---|---|---|---|
| e4 curiosity (0.41M) | 70% | 2.16 | 55.1 | 81 |
| e5 (0.75M) | **73%** | **1.13** | **69.6** | 114 |
Cortex at ~10k steps: cell accuracy 0.85 vs 0.80, changing-cell accuracy 0.86 vs 0.74. The bigger brain is smarter
per step of experience.

**Phase 7: caregiver and words.** A caregiver names a visible object ("food"/"ball") 25% of the time; a byte-level
text adapter (no tokenizer); the cortex also predicts the next heard bytes.
- **e6, word production** (which word comes next, given what Ultron sees): balanced accuracy **85%** at 15k steps (chance 50%).
- **Comprehension probe** (`scripts/words.py`): hearing a word did *not* change what Ultron expects to see
  (expected ball cells 0.360 silent vs 0.364 after hearing "ball"). Lesson: when words only name what's already
  visible, they carry no information, so the cortex has no reason to understand them.
- Fix: `world.speak_mode=mixed`, where half the time the caregiver names something **near but out of sight**. Words
  then predict the future, so comprehension pays off. Running as **e7**.

**30k-step results**
| 30k steps | Coverage | Faints/1k | Meals/1k |
|---|---|---|---|
| e4 curiosity (0.41M) | 80% | 0.20 | 84.5 |
| e5 scaled (0.75M) | 80% | **0.11** | **99.4** |
| e7 words, mixed mode (0.41M + text) | 78% | 0.09 | 88.0 |

**e7 word comprehension at 30k** (363 moments with nothing visible; one-step expectation while standing still):
| Heard | Expected food cells | Expected ball cells |
|---|---|---|
| silence | 0.223 | 0.524 |
| "food" | **0.249 (+12%)** | 0.499 (−5%) |
| "ball" | 0.218 (−2%) | **0.583 (+11%)** |
Hearing a word raises expectation of *that* object and lowers the other: comprehension is grounded and specific.
At 15k the effect was +22% for "food" and +3.5% for "ball"; in e6 (words only named visible things) it was ~0.

**Overnight**: `scripts/overnight.sh` waits for e5/e7, writes probes to `runs/overnight_results.txt`, then runs
**e8: Cortex L (1.28M params) + 2× world-model practice + words**, the largest brain this laptop can train in a
night, and probes it too.

## 2026-12-04 05:00 — Final results for e4 / e5 / e7 (60k steps per sibling)

| 60k steps | Params | Coverage | Faints/1k | Meals/1k | Cell acc | Changed acc | Ball top-1 |
|---|---|---|---|---|---|---|---|
| e4 curiosity | 0.41M | 80% | 0.062 | 95.6 | 0.930 | 0.912 | ~0.20 |
| e5 scaled | 0.75M | 78% | **0.016** | 96.1 | **0.948** | **0.932** | **0.30** |
| e7 words | 0.41M+text | 79% | 0.203 | 96.1 | 0.927 | 0.904 | 0.14 |

Probes with reflexes off (sampled): e5 76% coverage / 0.12 faints / 100 meals; e7 81% / 0.16 / 96.
Comprehension at 60k (e7): "ball" raises expected ball cells 0.609 → **0.683 (+12%)**; "food" raises food
0.153 → 0.165 (+8%).

**Scaling verdict so far:** the bigger cortex is the best world model (ball localization 30% vs 20%, chance 4%)
and the best at survival. **e8** (Cortex L, 1.58M params, words, 2× practice) started 05:00 and runs alone (~2.5 h).

**e8 at 30k** (1.58M params, words): coverage **82%** (best yet), faints 0.078, meals 92.4.
Comprehension: "ball" raises expected ball cells 0.500 → **0.783 (+57%)**, vs +11% for e7 at the same age;
"food" +3% only. A bigger brain understands words far more strongly.

## 2026-12-04 07:30 — e8 final: the largest brain (end of phase-1 scaling)

| e8 @ 60k (1.58M params, words) | |
|---|---|
| Fresh maps | coverage 81%, faints 0.047/1k, meals 102/1k, bumps 7.5/1k |
| Reflexes off | 81% / **0.00** / 102 |
| Cortex | cell acc **0.949**, changed acc 0.922, **ball localization 0.59** (e4 ~0.20, e5 0.30, chance 0.04) |
| Comprehension | "ball": expected ball cells 0.591 → **0.891 (+51%)**; "food": no effect |

Scaling verdict: every step up in brain size gave a smarter world model (ball 0.20 → 0.30 → 0.59) and equal or better
behaviour. The hardware limit is compute: e8 trained at ~220 env-steps/s and needed ~2.5 h.

# Phase 2 — optimization: less compute, no reinforcement learning, bigger and real worlds

New direction (user): make the best network use far less compute, drop RL, scale the world toward the real world.

**Design**
- `FastCortex`: the token transformer is replaced by a flat-percept MLP encoder (each cell keeps its own weights).
- **No RL**: `Planner` does model-predictive control on the innate drives (food when hungry, pain, place novelty,
  information gain) by rolling the cortex forward on its own predictions. Only self-supervised prediction learns.
- **System 1 / System 2**: a tiny `Habit` net imitates the planner (supervised) and acts when confident; the planner
  deliberates on uncertain steps plus 20% at random.
- **Compute-to-competence** metric: training CPU-seconds (evaluation excluded) until fresh-map coverage ≥ 75%,
  faints ≤ 0.3/1k and meals ≥ 80/1k.

**Debugging the no-RL cortex** (`P(ate)` from the world model, standing next to food):
| Fix | P(ate \| step onto food) | P(ate \| other action) |
|---|---|---|
| FastCortex as first built | 0.05 | 0.05 |
| + 4× more world-model updates, 10× weight on bodily events | 0.28 | 0.24 |
| + skip connection (prediction sees the current percept) | 0.30 | 0.25 |
| + separate interoceptive event head | 0.25 | 0.21 |
| + **action-conditional output layers** | **0.96** | **0.05** |
The ground truth is deterministic (P=1.0 vs 0.0) and the head alone could learn it. The cortex had learned
"food adjacent → maybe I eat" without using the action. With one output layer per action, Ultron's world model
knows that its own actions cause outcomes.

**RL baseline compute-to-competence** (e4 config, 32 siblings): first meets the bar at 15k steps:
77% / 0.31 faints / 84 meals at **1,067 training CPU-s** (it then fluctuates: 66% / 2.1 at 17.5k).

**Real world**: the webcam returns all-black frames (lens covered or dark room), so no camera run. The microphone
works, giving `RealWorld` with `real_source=mic`: a live log-spectrogram scene (24 bands × 32 time slices, 4 levels)
with a 5×5 attention window as gaze. It runs in real time (~11 steps/s); raw audio and frames never leave RAM.

## 2026-12-04 08:45 — The no-RL Ultron beats RL at 1/5.6 of the compute

**Why the planner could not explore at first.** Probing one trained planner (same moment, 6 independent plans):
scores were stay 6.4 against up/down/left/right 7.24 / 7.21 / 7.30 / 7.16. Only "don't stay" was a real preference, and
replans agreed on the best action 54% of the time. Novelty hashed the whole *imagined* 5×5 view, and an imagined view
almost never matches a remembered one exactly, so every direction looked equally new. That is also why the habit
never learned (loss ~1.4, near ln 5): there was no consistent choice to imitate.

**Fix: innate path integration (grid cells).** Ultron knows its own moves and feels its bumps, so it tracks its
position relative to where this home began; it resets on relocation and after fainting (waking up somewhere
unknown). Novelty = how often it has stood at that position; in planning, imagined moves predicted to bump don't
move it. Hand-coded, almost free, and it also works for gaze in the real world. Replan agreement rose to 0.77.
Planning also now uses common random continuations (every first action is followed by the same random tails).

**Other drives tried:** stronger weights (`w_novelty` 2, `w_food` 5) and an innate **food-sight** drive
(hunger × predicted food in view, nearer counts more) both helped only a little (best 73% / 0.81 at 10k), and both
regressed after ~10k steps as the innate wall reflex faded (bumps 14 → 35).

**Competence bar revised** to coverage ≥ 75% and faints ≤ 0.3/1k. The old "meals ≥ 80" rewarded RL's
overeating: energy drops 1/step and food restores 30, so survival needs ~33 meals/1k; the planner eats when
hungry (~50–60). RL's figure is unchanged under the new bar (it first passed at 15k).

| Compute to competence (training CPU-s, evaluation excluded) | Steps | CPU-s | Coverage | Faints/1k | Meals/1k |
|---|---|---|---|---|---|
| RL: A2C, transformer cortex, 32 siblings | 15,000 | 1,067 | 77% | 0.31 | 84 |
| **No RL: planner + path integration, FastCortex, 8 siblings** | **5,000** | **189** | **99.4%** | **0.00** | 60 |

At 2,500 steps (95 CPU-s) it already explored 99.4% of a never-seen map, with 0.50 faints.

**Holding competence**: `c2c_plan5` stayed competent through 15k steps (99.0–99.7% coverage, faints 0–0.13, bumps
falling 26 → 8 as the cortex learned walls after the innate reflex faded).

**Habit (System 1) does not take over yet.** Even with the felt familiarity of the 5 reachable spots as extra input
and soft (whole-preference) targets, the habit agrees with the planner's best action only ~40% of the time, while
the planner is confident (0.75–0.93 on its top choice). The planner's choice depends on familiarity several steps
away, which a reactive net does not see. Parked: compute is cut by sweeping the planner and learning schedule instead.

## Real world: hearing (`e10_hear`, 20k gaze-steps ≈ 40 min of live audio)

| steps | cell accuracy | copy baseline | accuracy where the sound changed |
|---|---|---|---|
| 1,000 | 0.80 | 0.69 | 0.84 |
| 5,000 | 0.80 | 0.64 | 0.87 |
| 10,000 | 0.76 | 0.61 | 0.85 |
| 20,000 | **0.73** | 0.56 | **0.82** |

Ultron predicts the next glimpse of the live spectrogram 17 points better than "nothing changes". Both numbers fall
over time because the room got more varied (the copy baseline drops too); the gap holds at 11–17 points.
Real-time cost: ~95 env-steps/s (8 gazes × ~12 frames/s), one CPU thread.

## 2026-12-04 — Optimization sweep: 31× less compute than RL

`scripts/c2c.py`: train, evaluate on fresh maps every 500 steps, stop at the first pass of the bar (coverage ≥ 75%,
faints ≤ 0.3/1k), report training CPU-s. All: FastCortex, no RL, path integration, food sight, habit off.

| variant | planning (futures × depth) | siblings | CPU-s | steps | vs RL (1,067 s) |
|---|---|---|---|---|---|
| **k1h1** | 1 × 1 | 8 | **33.9** | 2,000 | **31×** |
| h1_envs4 | 1 × 1 | 4 | 40.6 | 2,500 | 26× |
| h2_envs4 | 3 × 2 | 4 | 47.2 | 2,500 | 23× |
| h2_envs2 | 3 × 2 | 2 | 53.0 | 3,000 | 20× |
| h2 | 3 × 2 | 8 | 55.7 | 2,500 | 19× |
| k1h2_envs4 | 1 × 2 | 4 | 56.0 | 3,000 | 19× |
| k2h3 | 2 × 3 | 8 | 62.5 | 2,500 | 17× |
| h2_envs4_small (half cortex) | 3 × 2 | 4 | 71.9 | 4,500 | 15× |
| k2h3_roll16 (half learning) | 2 × 3 | 8 | 86.1 | 4,500 | 12× |
| envs4 | 3 × 4 | 4 | 87.0 | 3,500 | 12× |
| base | 3 × 4 | 8 | 108.1 | 3,500 | 10× |
| roll16 (half learning) | 3 × 4 | 8 | 144.7 | 6,000 | 7× |

Lessons:
- **Shallow look-ahead wins in this world.** Once the cortex predicts the consequences of each action (eat, bump)
  and path integration says where is unexplored, one imagined step is enough. Deep random rollouts add noise and cost.
- **Learning less often is a false saving**: it needs proportionally more steps (roll16 runs are the slowest).
- **Fewer siblings helps only down to ~4**: below that, experience arrives too slowly.
- **A smaller brain is not cheaper**: the half-size cortex needed 4,500 steps against 2,500. A bigger brain learns
  more per step, which points the next scaling round at brain size.

## Scaling again (round 3): bigger brain, bigger world

Exploration time in the test now scales with map area (200 × (size/12)² steps). Big world: 24×24 (4× area),
16 food, 4 balls, new home every 2,000 steps.

| run | world | brain | planning | steps | CPU-s |
|---|---|---|---|---|---|
| **brain2x_k1h1** | 12×12 | 2× (d 128, hidden 256) | 1 × 1 | **1,000** | **28.0** (38× less than RL) |
| big_k1h1 | 24×24 | 1× | 1 × 1 | plateau: faints 0.31–0.88 over 3–7k steps | — |
| **big_h2** | 24×24 | 1× | 3 × 2 | 4,000 | **101.4** |
| big_brain2x_k1h1 | 24×24 | 2× | 1 × 1 | 5,000 | 151.3 |

- A **bigger brain is cheaper**: the 2× cortex costs more per step but learns twice as fast per step.
- A **bigger world needs a little foresight**: with one imagined step, when no food is in view nothing pulls
  Ultron toward food, and every neighbour looks familiar in a well-explored area. Two steps fix it; a bigger brain
  alone does not.

## Round 4: brain size limit; big world mastered; real world with the efficient design

| run | world | brain | planning | steps | CPU-s |
|---|---|---|---|---|---|
| k1h1 | 12×12 | 1× | 1 × 1 | 2,000 | 33.9 |
| **brain2x_k1h1** | 12×12 | 2× | 1 × 1 | **1,000** | **28.0** |
| brain4x_k1h1 | 12×12 | 4× (d 256, hidden 512) | 1 × 1 | 1,000 | 66.1 |
| big_h2 | 24×24 | 1× | 3 × 2 | 4,000 | 101.4 |
| **big_h2_brain2x** | 24×24 | 2× | 3 × 2 | **3,000** | 111.1 |

Brain size pays off up to 2× (half the steps); at 4× it takes the same 1,000 steps for twice the compute, so the
**2× cortex is the sweet spot** for this world. The 4× world is mastered at 3,000 steps with a 2× brain and
2-step planning.

(Note: the sweep first crashed saving checkpoints into RAM-backed `/tmp`, 1.9 GB; temporary folders now live
under `runs/sweep/tmp` on disk.)

**Hearing with the efficient design** (`e11_hear`: 2× brain, 1-step planning, path integration of the gaze):
| at 20k steps | e10 (old) | e11 (new) |
|---|---|---|
| training CPU-s | 1,019 | **662** |
| cell accuracy | 0.73 | **0.80** |
| copy baseline | 0.56 | 0.57 |
| accuracy where the sound changed | 0.82 | **0.87** |
Accuracy held at 0.80–0.81 from 5k to 30k steps, against a copy baseline of 0.56–0.59.

**Brain-size curve** (12×12 world, 1-step planning, 8 siblings; evaluated every 500 steps):
| cortex | d / hidden | steps to competence | CPU-s |
|---|---|---|---|
| 1× | 64 / 128 | 2,000 | 33.9 |
| **2×** | 128 / 256 | **1,000** | **28.0** |
| 4× | 256 / 512 | 1,000 | 66.1 |
| 8× | 512 / 1024 | 1,000 | 170.8 |
Steps to competence stop falling after 2×, while each step costs more (8×: ~6× the 2× brain's cost per step).
On this laptop (2-core i3, no GPU) the limit is compute, not RAM. The best brain for this world is 2×; bigger brains
need a richer world (the 24×24 world already needs foresight, and the real world is far richer still).

## Phase 2 summary

| | RL (phase 1 best) | No RL (phase 2 best) |
|---|---|---|
| Compute to competence | 1,067 CPU-s | **28 CPU-s (38× less)** |
| Steps to competence | 15,000 | **1,000** |
| Fresh-map coverage | 77% | **98.7%** |
| Faints / 1k | 0.31 | 0.12 |
| What learns | cortex + actor + critic (policy gradient) | **cortex only (prediction)** |
| Bigger world (24×24) | not tried | mastered in 3,000 steps / 111 CPU-s |
| Real world | — | live hearing: 0.80 prediction accuracy vs 0.57 copy baseline |

What made the difference: action-conditional prediction (the cortex learned that *its own* actions cause outcomes),
innate path integration (grid cells) for novelty, and choosing actions by imagining one step with the cortex and
weighing the outcomes with the hand-coded drives.
Next: richer worlds for bigger brains (camera when the lens is uncovered; sound + vision together), longer
foresight with a learned value-free search, and a habit that can see place familiarity several steps away.

## Hardware ceiling, measured (`scripts/bench_plan.py`)

Fresh process per configuration, 8 siblings, learning while living, 40 s each; peak RAM = max RSS.
Real time = keeping up with live audio (8 gazes × ~12 frames/s ≈ 96 env-steps/s).

| world | brain | params | env-steps/s, 1 thread | env-steps/s, 4 threads | peak RAM | real time |
|---|---|---|---|---|---|---|
| 12×12 | 1× | 0.53M | 177 | 183 | 0.79 GB | yes |
| 12×12 | **2×** | 1.25M | 109 | 112 | 1.11 GB | **yes** |
| 12×12 | 4× | 3.47M | 47 | 53 | 1.76 GB | no |
| 24×24 | 1× | 0.53M | 169 | 160 | 0.80 GB | yes |
| 24×24 | **2×** | 1.25M | 102 | 104 | 1.12 GB | **yes** |
| 24×24 | 4× | 3.47M | 45 | 48 | 1.76 GB | no |
| 48×48 | 1× | 0.53M | 141 | 133 | 0.80 GB | yes |
| 48×48 | 2× | 1.25M | 90 | 92 | 1.12 GB | just under |

- The machine (i3, 2 cores / 4 threads, 3.8 GB) runs out of **compute before RAM**: the 4× brain still fits in
  1.76 GB but runs at half real time.
- Extra threads add only 3–12%: per-step work is many small operations, not large matrix multiplies.
- World size barely matters (Ultron only ever processes its 5×5 view) until the 48×48 simulation starts to cost.
- **The 2× brain is both the most efficient learner (28 CPU-s to competence) and the largest that lives in real
  time on this laptop.** The two independent limits agree.

## The world at the hardware edge: 48×48 (16× the area), mastered with innate food memory

The 2× brain (the largest that runs in real time) with 2-step planning plateaued in the 48×48 world (64 food,
16 balls): faints 0.31 → 0.69 → 0.56 → 0.75 → 0.50 → 1.00 over 2k–12k steps, while eating ~50/1k (enough on
average). It fainted when it had wandered far from any food in view; two steps of foresight cannot find it.

**Innate food memory** (`policy.w_food_memory`): with path integration Ultron remembers where it saw food, in its
own self-centred coordinates; cells seen without food are forgotten. When hungry it is pulled toward the nearest
remembered food (hunger × 1/(1+distance)). Hand-coded, like a simple hippocampal map. A unit test checks every
remembered position against the world's grid.

| run | world | steps to competence | CPU-s | coverage | faints/1k |
|---|---|---|---|---|---|
| brain2x_k1h1 | 12×12 | 1,000 | 28.0 | 98.7% | 0.12 |
| brain2x_k1h1 + food memory | 12×12 | 1,000 | 28.7 | 98.4% | **0.00** |
| huge_h2_brain2x | 48×48 | plateau (0.5–1.0 faints to 12k) | — | — | — |
| **huge_h2_brain2x + food memory** | **48×48** | **4,000** | **188.5** | 91.6% | **0.19** |

A world 16× the original area, mastered in 4,000 steps on the largest brain this laptop can run in real time,
without reinforcement learning.

## Hardware limits, measured to saturation (`scripts/bench_limits.py`)

Machine: Intel i3-5005U (2 cores / 4 threads, 2.0 GHz), 3.8 GB RAM (~2.1–2.4 GB available), zram + swap file.

**Compute saturation**: parallel lives, 2× brain, 1 thread each, 40 s:
| lives | total env-steps/s | per life |
|---|---|---|
| 1 | 108.5 | 108.5 |
| **2** | **141.6** | 70.0 / 71.6 |
| 3 | 124.2 | ~41 |
| 4 | 73.2 | 18.3 (RAM exhausted: ~4.4 GB needed, swapping) |
The CPU saturates at two lives (one per physical core, +30% total); a third life *lowers* throughput, and a
fourth also runs out of RAM. A six-life row was stopped at 85 MB free / 2 GB swapped to protect the machine.

**Memory ceiling**: brain doubling, 4 threads, 20 s each; peak = max RSS:
| brain | params | stored mind states | peak RAM | available | env-steps/s | |
|---|---|---|---|---|---|---|
| 1× | 0.53M | 117 MB | 0.79 GB | 2.07 GB | 186 | fits |
| 2× | 1.25M | 234 MB | 1.11 GB | 2.06 GB | 108 | fits, real time |
| 4× | 3.47M | 469 MB | 1.76 GB | 2.09 GB | 42 | fits |
| 8× | 11.1M | 938 MB | **2.60 GB** | 2.28 GB | 15 | **exceeds physical RAM** |
| 16× | 37.7M | 1,875 MB | needs ~3.1 GB | 2.43 GB | — | does not fit |
(The script's own estimate undercounts by ~200–850 MB; the verdicts above are from measured peak vs available.)
The episodic memory dominates growth: it stores the mind state of every remembered moment
(20,000 × 8 siblings × state size), so RAM scales with brain width even more than parameters do.

**The machine's limits for Ultron, all measured:**
- compute: 2 lives at once (~142 env-steps/s total); more is slower;
- real time: brains up to 2× keep up with live sound (≥ 96 env-steps/s);
- memory: the largest brain that fits in physical RAM is 4× (1.76 GB); 8× spills into swap, 16× cannot fit;
- learning efficiency: 2× is cheapest to competence; 4× and 8× learn no faster per step in these worlds.
Bigger brains would need either a richer world (to learn more per step) or a smaller episodic memory of mind
states (e.g. storing them in float16, or only every k-th step and recomputing the rest).

## Correction: the memory ceiling was a checkpoint artifact; learners pushed to the real limit

The 1.76 GB / 2.60 GB peaks above came mostly from **checkpointing**: every `live()` ends with a save, and
`torch.save` pickled the episodic memory as full-capacity numpy arrays (all 20,000 slots per sibling, filled or
not, plus a pickled copy in RAM). A probe showed the 4× brain *living* in 473 MB. Fix: save only the filled part, as
tensors that `torch.save` streams to disk; full capacity is rebuilt on load and old checkpoints still load.

**Memory ceiling, remeasured** with episodic memory completely full (the worst case of a long life) + checkpoints:
| brain | params | peak RAM before | **peak RAM now** | env-steps/s now | fits in physical RAM |
|---|---|---|---|---|---|
| 1× | 0.53M | 0.79 GB | **0.51 GB** | 269 | yes |
| 2× | 1.25M | 1.11 GB | **0.60 GB** | 181 | yes |
| 4× | 3.47M | 1.76 GB | **0.79 GB** | 86 | yes |
| **8×** | **11.1M** | 2.60 GB (swap) | **1.21 GB** | 26 | **yes: the ceiling** |
| 16× | 37.7M | — | needs ~2.8 GB | — | no (2.05 GB available) |
The fix also made every size 45–100% faster. The 2× brain now runs at ~1.9× real time (181 vs ~96 needed).

**Learners at the limit**: two lives at once (the measured compute saturation of this CPU), 48×48 world with food
memory, 2-step planning, 8 evaluation maps:
| brain | steps to competence | CPU-s | coverage | faints/1k |
|---|---|---|---|---|
| 2× (earlier run) | 4,000 | 188.5 | 91.6% | 0.19 |
| **4×** | **2,000** | 213.1 | 92.0% | 0.25 |
| 8× (largest that fits) | not reached: 0.38 faints at 2,000 (537 CPU-s), 0.75 at 4,000 (1,026 CPU-s); stopped | | 94.6% | |
In the 48×48 world a bigger brain *does* learn faster per step (4× needs half the steps of 2×), unlike the 12×12
world where steps stopped falling after 2×: a richer world makes more brain worthwhile. Past 4×, more brain mostly
costs more compute: the 8× brain spent 2.5× the CPU of 4× to reach about the same point.

**8× verdict**: at 4,000 steps the 8× brain had spent 1,026 CPU-s (4.8× what the 4× brain needed to reach competence)
and was still fainting 0.75/1k, worse than at 2,000. At the RAM ceiling the biggest brain is both slower per
CPU-second and no better per step. On this laptop the useful range is **2× (cheapest; real time) to 4× (fewest steps in
the big world)**; 8× is where the hardware stops paying back.

## Real world at the machine's limit (`scripts/bench_real.py`, `e12_hear`)

Camera rechecked: still all-black frames (mean 0, max 0), so vision cannot be tested on this machine as it is.

**Real-time ceiling for hearing** (microphone produces 15.0–15.1 frames/s; ~30 s per configuration):
| brain | gazes | scene | frames processed/s | env-steps/s |
|---|---|---|---|---|
| 2× | 8 | 24×32 | 11.3 | 91 |
| **2×** | **16** | 24×32 | 11.0 | **175** |
| 2× | 8 | 48×64 | 11.7 | 94 |
| 4× | 8 / 16 | 24×32 | 8.5 / 8.6 | 68 / 137 |
| 4× | 8 | 48×64 | 8.6 | 69 |
| 8× | 8 | 24×32 | 3.0 | 24 |
No configuration processes every frame: even the 2× brain is slightly compute-bound in real time. More gazes are
nearly free (batched) and so is a 4× finer scene, so the most real experience per second this laptop can take in is
**2× brain, 16 gazes, 48×64 hearing scene**.

**Hearing life at that limit** (`e12_hear`, 30k steps × 16 gazes = 480k gaze-steps of live sound, ~199 env-steps/s):
| steps | cell accuracy | copy baseline | where the sound changed |
|---|---|---|---|
| 5,000 | 0.773 | 0.553 | 0.857 |
| 10,000 | 0.809 | 0.611 | 0.863 |
| 15,000 | 0.806 | 0.576 | 0.852 |
| 20,000 | 0.803 | 0.566 | 0.858 |
| 25,000 | 0.811 | 0.593 | 0.860 |
| 30,000 | **0.797** | 0.569 | **0.851** |
Against `e11_hear` (8 gazes, 24×32: 0.80 vs 0.57–0.59): the same 21–23-point margin over "nothing changes" on a scene
with 2× the frequency bands and 2× the time slices, while taking in 2× the real experience per second.

**8× brain run to completion** (`ceiling_8x_48_full`: 48×48 world, food memory, 2-step planning, run to its
20,000-step limit at low priority):
| steps | CPU-s | coverage | faints/1k |
|---|---|---|---|
| 4,000 | 1,100 | 90.2% | 0.50 |
| 8,000 | 2,201 | 92.5% | 0.50 |
| 12,000 | 3,185 | 92.4% | 0.50 |
| 16,000 | 4,349 | 91.7% | 0.62 |
| 20,000 | 5,330 | 93.6% | 0.50 |
It never reached competence: flat at ~0.5 faints from 4k to 20k steps after 25× the CPU the 4× brain needed
(213 s, 2,000 steps). The largest brain that fits in this laptop's RAM is past the point of diminishing returns:
in the 48×48 world it learns no better per step and far slower per CPU-second.

## Final state of phase 2 (all measured on this laptop)
- **No RL.** Only the cortex learns, by predicting its senses; actions come from imagining their outcomes and weighing
  them with hand-coded drives.
- **Compute.** Competence in 28 CPU-s against 1,067 for the best RL version (38× less).
- **Hardware limits.** CPU saturates at 2 lives at once (142 env-steps/s total). The largest brain that fits in RAM
  with a full lifetime of memory is 8× (11M params, 1.21 GB). 16× does not fit.
- **Useful range.** 2× brain (cheapest; the only size near real time) to 4× (fewest steps in the biggest world);
  8× does not pay back.
- **World.** Up to 48×48 (16× the area): competent in 2,000 steps with the 4× brain, 4,000 with the 2×.
- **Real world.** Hearing at the machine's real-time limit (2× brain, 16 gazes, 48×64 scene, ~199 env-steps/s):
  0.80 prediction accuracy against 0.57 for "nothing changes". Vision untested: the camera returns black frames.
