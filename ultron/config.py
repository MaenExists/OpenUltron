"""Configuration: nested dataclasses with YAML overrides."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass
class WorldCfg:
    size: int = 12               # full grid incl. border walls
    view: int = 5                # egocentric view (odd)
    n_food: int = 4
    wall_density: float = 0.10
    n_balls: int = 1
    energy_max: float = 100.0
    energy_decay: float = 1.0
    food_value: float = 30.0
    relocate_every: int = 3000   # new map ("move house") every N steps; 0 = never
    caregiver: bool = False      # Phase 7: a caregiver sometimes names a visible object
    speak_prob: float = 0.25
    kind: str = "grid"           # grid | real (live sensors)
    real_source: str = "camera"  # camera | mic
    speak_mode: str = "visible"  # visible: name what's in view; mixed: half the time name what's near but unseen
    near_radius: int = 4         # "near" = within this Chebyshev distance but outside the view


@dataclass
class CortexCfg:
    d: int = 64
    heads: int = 4
    layers: int = 2
    ff: int = 128
    hidden: int = 128            # recurrent state size
    seq_len: int = 16
    batch: int = 32
    lr: float = 1e-3
    snapshot_every: int = 25     # updates between "old self" snapshots (learning progress)
    kind: str = "transformer"    # transformer | fast (FastCortex: flat percept MLP encoder)
    spatial: int = 0             # >0: keep this many dims per view cell in the latent (spatial latent)
    salience_weight: float = 0.0 # extra prediction-loss weight on cells that change (innate attention to motion)
    event_weight: float = 1.0    # weight on bodily-event prediction (ate, bumped): innate interoceptive salience
    imagine: bool = False        # Phase 5: latent prior + reward head + dreaming
    horizon: int = 10            # imagination steps
    imagine_starts: int = 256    # start states per dream


@dataclass
class InnateCfg:
    w_novelty: float = 1.0
    w_progress: float = 2.0
    w_surprise: float = 0.1
    w_homeostasis: float = 1.0
    death_penalty: float = 5.0
    hunger_gates_curiosity: bool = True
    hunger_floor: float = 0.25     # energy at/below which curiosity is fully suppressed
    hunger_full: float = 0.6       # energy at/above which curiosity is unsuppressed
    w_pain: float = 0.1
    boredom_window: int = 2000
    boredom_entropy_boost: float = 3.0
    reflexes: bool = True
    reflex_strength: float = 2.0
    reflex_halflife: int = 200_000  # steps; infant reflexes fade with age
    novelty_decay: float = 0.9999


@dataclass
class PolicyCfg:
    rollout: int = 32
    gamma: float = 0.97
    lam: float = 0.95
    lr: float = 7e-4
    entropy: float = 0.01
    value_coef: float = 0.5
    hidden: int = 128
    imagine_coef: float = 1.0    # weight of dreamed experience in policy learning
    fast_path: bool = True       # policy also sees the raw percept (subcortical shortcut), not only the cortex
    cortex_input: bool = True    # policy sees the cortex state [h, z] (ablation switch)
    two_stream: bool = True      # separate sensory and cortical actor streams, cortex gated in
    mode: str = "a2c"            # a2c (reinforcement learning) | plan (no RL: model-predictive planning on innate drives)
    plan_k: int = 6              # random continuations per first action
    plan_horizon: int = 4
    plan_gamma: float = 0.9
    plan_temp: float = 0.1
    w_food: float = 3.0
    w_pain: float = 1.0
    w_novelty: float = 1.0
    w_info: float = 0.5
    reflex_scale: float = 0.25
    w_food_sight: float = 0.0    # innate: when hungry, like views with (predicted) food in them, nearer = better
    path_integration: bool = False  # innate odometry: novelty = visits to the self-tracked position (grid cells)
    w_food_memory: float = 0.0   # innate: when hungry, pulled toward the nearest remembered food (needs path_integration)
    mask_ball: bool = True       # treat cell type 3 as an unlearnable distractor (gridworld ball); off in real worlds
    habit: bool = False          # System 1 habit net distilled from the planner (supervised)
    plan_prob: float = 0.2       # with a habit: always deliberate on this fraction of steps...
    habit_conf: float = 0.8      # ...and whenever the habit's top action probability is below this
    habit_lr: float = 1e-3
    gate_init: float = 0.1


@dataclass
class MemoryCfg:
    capacity_per_env: int = 20_000   # steps kept per sibling
    sleep_every: int = 20_000        # env-steps (per sibling) between sleeps
    sleep_updates: int = 100


@dataclass
class LifeCfg:
    n_envs: int = 32                 # siblings sharing one brain
    total_steps: int = 2_000_000     # per sibling
    wm_updates_per_rollout: int = 1
    log_every: int = 2000
    checkpoint_every: int = 50_000
    threads: int = 2
    seed: int = 0
    min_free_mb: int = 300           # memory guard
    curiosity: bool = True           # ablation switch
    eval_envs: int = 32
    eval_survival_steps: int = 2000
    eval_every: int = 0              # >0: evaluate every N steps (otherwise after each sleep)


@dataclass
class Config:
    name: str = "v0"
    world: WorldCfg = field(default_factory=WorldCfg)
    cortex: CortexCfg = field(default_factory=CortexCfg)
    innate: InnateCfg = field(default_factory=InnateCfg)
    policy: PolicyCfg = field(default_factory=PolicyCfg)
    memory: MemoryCfg = field(default_factory=MemoryCfg)
    life: LifeCfg = field(default_factory=LifeCfg)

    def to_dict(self) -> dict:
        return asdict(self)


def _merge(obj, overrides: dict):
    for k, v in overrides.items():
        if not hasattr(obj, k):
            raise KeyError(f"unknown config key: {k}")
        cur = getattr(obj, k)
        if is_dataclass(cur) and isinstance(v, dict):
            _merge(cur, v)
        else:
            typ = type(cur)
            setattr(obj, k, typ(v) if typ in (int, float, bool, str) else v)
    return obj


def load(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    cfg = Config()
    if path:
        data = yaml.safe_load(Path(path).read_text()) or {}
        _merge(cfg, data)
    if overrides:
        _merge(cfg, overrides)
    return cfg


def parse_dotted(pairs: list[str]) -> dict:
    """['life.n_envs=8', 'name=x'] -> nested dict."""
    out: dict = {}
    for p in pairs:
        key, val = p.split("=", 1)
        try:
            val = yaml.safe_load(val)
        except yaml.YAMLError:
            pass
        d = out
        parts = key.split(".")
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = val
    return out
