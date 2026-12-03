# OpenUltron — Plan for a Baby AGI ("Ultron")

> Goal: build a system that **learns from its own experience**, keeps learning for its whole life,
> and **seeks** on its own initiative, rather than a frozen next-token predictor.

---

## 0. Design principles

1. **Experience over text.** Ultron learns by acting in a world and seeing what happens, not by reading the internet.
2. **Prediction of the world, not of tokens.** The core objective is to predict the *next state of the world* (in a learned latent space), then use that model to plan.
3. **Innate drives are hand-coded, knowledge is learned.** Evolution gives animals instincts, not facts. We do the same.
4. **Never stops learning.** No separate training and inference phases. Weights update while it lives.
5. **Sustainable.** It must run on modest hardware (one GPU) for weeks, with persistent state that survives restarts.
6. **Measurable.** Every capability has a test: "developmental milestones".

---

## 1. A correction to the original idea

**Idea:** "Take an already smart model and strip out its data, keeping the system."

**Problem:** in an LLM the smartness *is* the data. The weights hold all of its knowledge and skill. If you remove the learned weights, what's left is the **architecture**, a blank brain with random numbers. No "smart but empty" version exists.

**What we take from the best models:** their **architectural ideas**, not their weights. This includes transformer and attention blocks, Mixture-of-Experts, sparse and linear attention for long memory, and the RL methods used in post-training.

**What we hand-code (innate, not trained):** the **drives and reflexes** that make Ultron *seek*.
We do not hand-set the weights of a big network. That's impossible at scale, and biology doesn't do it either. The genome is about 750 MB. It doesn't specify the brain's ~100 trillion synapses. It specifies **wiring rules, learning rules and drives**. Ultron's innate core works the same way.

*(Optional later experiment: plug in a frozen pretrained encoder as an "evolved visual cortex" and compare it against a fully blank Ultron. See Phase 8.)*

---

## 2. Architecture

```
                ┌──────────────────────────────────────────────┐
                │                  WORLD                        │
                │   (sandbox: gridworld → 3D → caregiver)       │
                └───────────────┬───────────────▲───────────────┘
                     raw signals│               │actions
                ┌───────────────▼───────┐       │
                │ 1. INPUT PORTING (IPS)│       │
                │ adapters → normalize →│       │
                │ encode → percepts     │       │
                └───────────────┬───────┘       │
                                │ percept vectors
   ┌────────────────────┐   ┌───▼──────────────────────┐   ┌─────────────────┐
   │ 2. INNATE CORE     │◄──┤ 3. WORLD MODEL ("cortex")│──►│ 5. POLICY /     │
   │ ("brainstem")      │   │ predicts next latent     │   │ PLANNER         │
   │ hand-coded drives: │   │ state; prediction error  │   │ actor-critic +  │
   │ curiosity, energy, │──►│ = learning + curiosity   │   │ imagined        │
   │ novelty, boredom,  │   └───▲──────────────┬───────┘   │ rollouts        │
   │ reflexes           │       │              │           └────────┬────────┘
   └─────────┬──────────┘   ┌───┴──────────────▼───────┐            │
             │ intrinsic    │ 4. MEMORY                │            │
             │ reward       │ working / episodic /     │◄───────────┘
             └─────────────►│ consolidated (sleep)     │
                            └──────────────────────────┘
                 6. LIFELONG LEARNING LOOP (wake ⇄ sleep)
```

### 2.1 Input Porting System (IPS): "the senses"
Takes any raw data and converts it into one common form the brain can consume.

- **Adapters**, one per modality: `grid` (symbolic cells), `vision` (pixels → patches), `text` (raw bytes, no pretrained tokenizer), `audio` (later), `proprioception` (its own energy, position and last action).
- **Pipeline:** `raw → adapter → normalize → chunk → encode → Percept`
- **Percept** = `{modality, timestamp, vectors[N×D], salience}`. Every sense ends up as a set of D-dimensional vectors, so the core never needs to know which sense the data came from.
- Encoders are **learned online**, apart from a few fixed low-level filters (edges, change detection), which are innate.
- **Salience tagging** (innate): change, motion, and surprise get flagged for attention.

### 2.2 Innate Core: "the brainstem" (hand-coded, never trained)
This is the "encoded behaviour" that makes Ultron *seek*. It's written as code and small fixed circuits.

| Drive | Signal | Effect |
|---|---|---|
| **Curiosity** | *Learning progress*: how much the world model's prediction error is **dropping** in an area | Seeks things it can learn, not just noise |
| **Novelty** | Distance of the current state from episodic memory | Explores the unseen |
| **Homeostasis** | Internal variables: energy, "health" | Survival pressure gives it real goals |
| **Boredom** | Learning progress ≈ 0 for too long | Moves on and tries something else |
| **Social** (later) | Attention from or interaction with the caregiver | Grounds language |

Reflexes are innate action patterns, such as "orient toward salient change" and "retreat from damage".
The innate core outputs an **intrinsic reward** and **attention biases**. It is never modified by learning. That keeps the motivation stable for its whole life.

### 2.3 World Model: "the cortex" (learned from random init)
- A transformer (small to start: 10–50M parameters, possibly MoE later) over a sequence of percepts and actions.
- **Objective:** predict the *next latent state* (JEPA/Dreamer-style), **not** pixels or tokens.
- Prediction error drives (a) its own learning and (b) the curiosity signal.

### 2.4 Memory
- **Working memory:** the recent context window.
- **Episodic memory:** a store of experiences, indexed by embedding, used for novelty and replay.
- **Consolidation ("sleep"):** periodically replay important episodes into the weights. This is the defense against catastrophic forgetting.

### 2.5 Policy and planning: "basal ganglia"
- An actor-critic trained on **intrinsic + extrinsic reward**.
- **Imagination:** roll the world model forward to plan before acting.

### 2.6 Lifelong loop
```
loop forever:
  observe → IPS → percepts
  world_model.update(prediction error)        # learns every step
  reward = innate_core(percepts, internal_state, learning_progress)
  action = policy(plan with world model)
  act in world; store episode
  every N steps: SLEEP → replay + consolidate + checkpoint
```

---

## 3. Phased roadmap

| Phase | Build | Milestone (test) |
|---|---|---|
| **0. Foundations** | Repo, config, logging, metrics dashboard, checkpoint/resume | Ultron survives a restart with its state intact |
| **1. World v0** | Gridworld: walls, food (energy), objects that move or respond, hazards | Deterministic, scriptable, fast (>10k steps/s) |
| **2. IPS v0** | `grid` + `proprioception` adapters, Percept format, salience | Any world signal → Percept |
| **3. Innate Core v0** | Energy homeostasis, novelty, learning-progress curiosity, reflexes | A random-weight Ultron already *moves toward* novelty and food |
| **4. World Model v0** | Small transformer, latent prediction, online updates | Prediction error falls over time; it predicts object motion |
| **5. Policy + planning** | Actor-critic + imagined rollouts | Survives indefinitely; explores >90% of the map; uses objects |
| **6. Memory + sleep** | Episodic store, replay, consolidation | Learns room B without forgetting room A |
| **7. Caregiver + language** | Scripted teacher agent that names objects; `text` byte adapter | Grounded words: "food" → goes to food |
| **8. Scale-up** | Pixel vision, richer 3D world, MoE core; *experiment:* frozen pretrained encoder vs blank | Transfers skills to new worlds |

### Developmental milestone suite (`tests/milestones/`)
Object permanence, cause → effect, tool use, detour planning, novelty preference, word grounding, retention over time.
These track whether Ultron is *getting smarter* over time, apart from whether the code works.

---

## 4. Proposed repo layout

```
OpenUltron/
├── PLAN.md
├── pyproject.toml
├── configs/               # yaml per experiment
├── ultron/
│   ├── world/             # environments (gridworld first)
│   ├── ips/               # Input Porting System: adapters, percept, salience
│   ├── innate/            # drives, reflexes, homeostasis (hand-coded)
│   ├── cortex/            # world model
│   ├── memory/            # working, episodic, consolidation
│   ├── policy/            # actor-critic, planner
│   ├── life.py            # the lifelong wake/sleep loop
│   └── persistence.py     # checkpoints, state
├── tests/
│   ├── unit/
│   └── milestones/        # developmental tests
└── dashboard/             # live metrics: prediction error, curiosity, coverage
```

**Stack:** Python 3.12, PyTorch, NumPy, single GPU (CPU fallback for phases 0–3).

---

## 5. Risks and open questions

- **Noisy-TV problem:** naive curiosity gets hooked on randomness. Mitigation: reward *learning progress*, not raw error.
- **Catastrophic forgetting:** mitigated by sleep/replay. Watch it closely.
- **Reward hacking of homeostasis:** keep the innate core outside the learnable system.
- **Sample efficiency:** a blank brain learns slowly. Measure, don't assume.
- **Safety:** Ultron lives only in its sandbox world. It gets no network or file access to the host system.

## 6. v0 "Petri dish" — sized for the dev machine

Dev machine (checked 2026-12-04): Intel i3-5005U (2 cores, 4 threads, 2015), 3.7 GB RAM (~1.3 GB free), **no GPU**, 84 GB disk free.

- World: 10×10 to 12×12 gridworld, partially observed (5×5 view), with food, walls, and one moving object.
- Brain: **~0.5–2M parameters**, PyTorch on CPU, 2–4 layers, d=64–128.
- Expected speed (rough estimate, to be measured): ~50–200 steps/s, i.e. ~5M steps/day.
- Memory budget: up to ~2–2.5 GB is OK (other apps get closed for runs). A guard stops the run cleanly before the OS runs out of memory, so there's no crash. The larger RAM goes to a bigger in-memory episodic/replay buffer. Model size is limited by CPU speed, not RAM.
- **Go/no-go tests:**
  1. The world model's prediction error falls steadily, and it predicts the moving object.
  2. Curiosity-driven Ultron covers the map **significantly faster than a random agent** (the key test).
  3. Ultron keeps its energy up indefinitely, with no reward except the innate drives.
- If all three pass, scale up: Kaggle/Colab free GPUs → rented GPU (RTX 4090 class) → multi-GPU. The code is device-agnostic and config-driven, so the same code runs everywhere.

## 7. Decisions needed

1. Hardware: which GPU? (This sets the model size.)
2. Fully blank core (pure), or allow an optional pretrained encoder experiment later? (The plan assumes blank.)
3. First world: custom gridworld (recommended, full control) or an existing one (MiniGrid / Crafter)?
