"""Ultron's life: the lifelong wake/sleep loop.

There is no separate training and inference. Every step Ultron senses, predicts, feels its
innate drives, acts, remembers, and learns. Periodically it sleeps: it replays surprising
memories into its cortex and saves its whole state to disk.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ultron import persistence
from ultron.cortex.fast import FastCortex
from ultron.cortex.world_model import Cortex
from ultron.policy.planner import Habit, Planner
from ultron.innate.core import InnateCore
from ultron.ips.percept import IPS
from ultron.memory.replay import EpisodicMemory
from ultron.policy.actor_critic import ActorCritic, TwoStreamActorCritic, a2c_loss, gae
from ultron.world.gridworld import ACTIONS, BALL, GridWorld, N_ACTIONS


def _percept_tensors(p):
    feats = {k: t.features for k, t in p.modalities.items()}
    sal = {k: t.salience for k, t in p.modalities.items()}
    return feats, sal


def _target(p):
    g = p.modalities["grid"].features.argmax(-1)          # (B, N)
    body = p.modalities["body"].features[:, 0]            # (B, 8)
    return g, body


def _word_accuracy(words) -> float:
    """Of the steps where the caregiver spoke, how often does the cortex rate the right word as more likely?"""
    from ultron.world.gridworld import WORDS
    cands = torch.stack([torch.frombuffer(bytearray(w), dtype=torch.uint8).long() for w in WORDS.values()])  # (K, L)
    hit = torch.zeros(len(cands))
    n = torch.zeros(len(cands))
    for logits, target in words:
        spoke = target.sum(-1) > 0
        if not spoke.any():
            continue
        lp = logits[spoke].log_softmax(-1)                                    # (m, L, 256)
        scores = torch.stack([lp.gather(-1, c.view(1, -1, 1).expand(lp.shape[0], -1, 1)).sum((1, 2)) for c in cands], -1)
        truth = torch.stack([(target[spoke] == c).all(-1) for c in cands], -1).float().argmax(-1)
        correct = scores.argmax(-1) == truth
        for k in range(len(cands)):
            hit[k] += (correct & (truth == k)).sum()
            n[k] += (truth == k).sum()
    seen = n > 0
    # balanced accuracy: mean over words of per-word accuracy (chance = 1/len(WORDS))
    return (hit[seen] / n[seen]).mean().item() if seen.any() else float("nan")


class Brain(torch.nn.Module):
    """Everything learnable. The innate core is deliberately *not* in here."""

    def __init__(self, specs, cfg):
        super().__init__()
        self.cortex = FastCortex(specs, cfg.cortex) if cfg.cortex.kind == "fast" else Cortex(specs, cfg.cortex)
        self.plan_mode = cfg.policy.mode == "plan"
        raw_in = sum(f * n for k, (f, n) in specs.items() if k != "text")
        # with path integration the habit also feels how familiar each reachable spot is (5 numbers)
        habit_in = raw_in + (N_ACTIONS if cfg.policy.path_integration else 0)
        self.habit = Habit(habit_in) if (self.plan_mode and cfg.policy.habit) else None
        self.fast_path = cfg.policy.fast_path
        # the fast pathway carries body + vision; words go through the cortex only
        raw = sum(f * n for k, (f, n) in specs.items() if k != "text") if self.fast_path else 0
        self.cortex_input = cfg.policy.cortex_input
        ctx = self.cortex.state_dim + cfg.cortex.d if self.cortex_input else 0
        if ctx and raw and cfg.policy.two_stream:
            self.policy = TwoStreamActorCritic(ctx, raw, cfg.policy.hidden, cfg.policy.gate_init)
        else:
            self.policy = ActorCritic(ctx + raw, cfg.policy.hidden)

    def policy_input(self, h, z, percept=None):
        """[memory state, cortical summary, (raw percept via the fast pathway)]"""
        if not self.fast_path:
            return torch.cat([h, z], -1)
        raw = torch.cat([t.features.flatten(1) for k, t in percept.modalities.items() if k != "text"], -1)
        return torch.cat([h, z, raw], -1) if self.cortex_input else raw


def _seq_batch_to_feats(batch, N, text=False):
    """Replay batch (b, T+1, ...) -> flattened modality dicts for the encoder."""
    b, T1 = batch["view"].shape[:2]
    view = batch["view"].reshape(b * T1, N)
    feats = {"grid": F.one_hot(view, 4).float(), "body": batch["body"].reshape(b * T1, 1, -1)}
    sal = {"grid": batch["gsal"].reshape(b * T1, N), "body": batch["bsal"].reshape(b * T1, 1)}
    if text:
        u = batch["utter"].reshape(b * T1, -1)
        feats["text"] = F.one_hot(u, 256).float()
        sal["text"] = (u > 0).float()
    return feats, sal, view.view(b, T1, N), batch["body"]


class Ultron:
    def __init__(self, cfg, run_dir: str | Path, eval_hook=None):
        self.cfg = cfg
        L = cfg.life
        torch.manual_seed(L.seed)
        torch.set_num_threads(L.threads)
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        if cfg.world.kind == "real":
            from ultron.world.realworld import RealWorld
            self.world = RealWorld(cfg.world, L.n_envs, seed=L.seed)
        else:
            self.world = GridWorld(cfg.world, L.n_envs, seed=L.seed)
        self.ips = IPS(cfg.world, L.n_envs)
        self.brain = Brain(self.ips.specs, cfg)
        self.old_cortex = copy.deepcopy(self.brain.cortex).requires_grad_(False)
        self.innate = InnateCore(cfg.innate, L.n_envs, cfg.world.view, curiosity=L.curiosity)
        self.N = self.ips.grid.n_tokens
        self.text = self.ips.text is not None
        self.memory = EpisodicMemory(L.n_envs, cfg.memory.capacity_per_env, self.N, self.ips.body.feat_dim,
                                     self.brain.cortex.state_dim, seed=L.seed,
                                     text_len=self.ips.text.n_tokens if self.ips.text else 0)
        self.opt_wm = torch.optim.Adam(self.brain.cortex.parameters(), lr=cfg.cortex.lr)
        self.opt_pi = torch.optim.Adam(self.brain.policy.parameters(), lr=cfg.policy.lr)
        self.guard = persistence.MemoryGuard(L.min_free_mb)
        self.planner = Planner(cfg.policy, L.n_envs, seed=L.seed) if cfg.policy.mode == "plan" else None
        self.opt_habit = (torch.optim.Adam(self.brain.habit.parameters(), lr=cfg.policy.habit_lr)
                          if self.brain.habit is not None else None)
        self.habit_buf = []
        self.rng = np.random.default_rng(L.seed + 1)
        self.eval_hook = eval_hook

        self.steps = 0          # per-sibling steps lived
        self.wm_updates = 0
        self.sleeps = 0
        self._fresh_start()
        self.log_f = None
        self.stats = {}

    # --------------------------------------------------------------- state
    def _fresh_start(self):
        B, H = self.cfg.life.n_envs, self.brain.cortex.state_dim
        self.obs = self.world.reset()
        self.ips.reset()
        self.info = None
        self.last_action = np.zeros(B, np.int64)
        self.h = torch.zeros(B, H)
        self.h_old = torch.zeros(B, H)
        self.pred = None
        self.pred_old = None

    def state_dict(self):
        return {
            "cfg": self.cfg.to_dict(), "brain": self.brain.state_dict(), "old_cortex": self.old_cortex.state_dict(),
            "opt_wm": self.opt_wm.state_dict(), "opt_pi": self.opt_pi.state_dict(),
            "innate": self.innate.state_dict(), "memory": self.memory.state_dict(), "world": self.world.state_dict(),
            "steps": self.steps, "wm_updates": self.wm_updates, "sleeps": self.sleeps,
            "obs": self.obs, "last_action": self.last_action, "h": self.h, "h_old": self.h_old,
            "ips_prev": self.ips.grid.prev, "torch_rng": torch.get_rng_state(), "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, s):
        self.brain.load_state_dict(s["brain"], strict=False)  # newer modules may be absent in old checkpoints
        self.old_cortex.load_state_dict(s["old_cortex"], strict=False)
        self.opt_wm.load_state_dict(s["opt_wm"])
        self.opt_pi.load_state_dict(s["opt_pi"])
        self.innate.load_state_dict(s["innate"])
        self.memory.load_state_dict(s["memory"])
        self.world.load_state_dict(s["world"])
        for k in ("steps", "wm_updates", "sleeps", "obs", "last_action", "h", "h_old"):
            setattr(self, k, s[k])
        self.ips.grid.prev = s["ips_prev"]
        torch.set_rng_state(s["torch_rng"])
        self.rng.bit_generator.state = s["rng"]
        self.info = None
        self.pred = self.pred_old = None

    def save(self):
        persistence.save(self.dir / "ultron.pt", self.state_dict())

    def try_resume(self) -> bool:
        s = persistence.load(self.dir / "ultron.pt")
        if s is None:
            return False
        self.load_state_dict(s)
        return True

    # --------------------------------------------------------------- learning
    def learn_world(self, batch_size=None, prioritized=False):
        c = self.cfg.cortex
        batch = self.memory.sample(batch_size or c.batch, c.seq_len, recent=None, prioritized=prioritized)
        if batch is None:
            return None
        cx = self.brain.cortex
        b, T1 = batch["view"].shape[:2]
        feats, sal, view, body = _seq_batch_to_feats(batch, self.N, self.text)
        utter = batch["utter"] if self.text else None
        z = cx.encode(feats, sal).view(b, T1, -1)
        h = batch["h0"]
        errs, preds, hs, pball, words = [], [], [], [], []
        for t in range(T1 - 1):
            h = cx.step(z[:, t], h)
            hs.append(h)
            pred = cx.predict(h, batch["action"][:, t])
            w = None
            if c.salience_weight:
                w = 1.0 + c.salience_weight * (view[:, t + 1] != view[:, t]).float()
            tgt = (view[:, t + 1], body[:, t + 1]) + ((utter[:, t + 1],) if self.text else ())
            errs.append(cx.error(pred, tgt, reduce=False, weight=w, event_weight=c.event_weight))
            if self.text:
                words.append((pred[2].detach(), utter[:, t + 1]))
            preds.append(pred[0].argmax(-1))
            pball.append(pred[0][..., BALL].detach())
        err = torch.stack(errs, 1)                                     # (b, T)
        mask = (~batch["reset"][:, 1:]).float()
        loss = (err * mask).sum() / mask.sum().clamp(min=1)
        extra = {}
        if c.imagine:
            H = torch.stack(hs, 1)                                     # (b, T, hidden)
            z_hat, r_hat = cx.imagine_step(H.flatten(0, 1), batch["action"][:, :-1].flatten())
            lz = ((z_hat.view(b, T1 - 1, -1) - z[:, 1:].detach()) ** 2).mean(-1)
            lr_ = (r_hat.view(b, T1 - 1) - batch["rew"][:, :-1]) ** 2
            m = mask.sum().clamp(min=1)
            loss_z, loss_r = (lz * mask).sum() / m, (lr_ * mask).sum() / m
            loss = loss + 10.0 * loss_z + loss_r
            extra = {"prior_loss": loss_z.item(), "reward_loss": loss_r.item()}
            self._dream_starts = (H.detach().flatten(0, 1), z[:, 1:].detach().flatten(0, 1))
        self.opt_wm.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cx.parameters(), 5.0)
        self.opt_wm.step()
        self.wm_updates += 1
        if self.wm_updates % c.snapshot_every == 0:
            self.old_cortex.load_state_dict(cx.state_dict())
            self.h_old = self.h.clone()
        # priorities + metrics
        with torch.no_grad():
            e0 = err[:, 0].numpy().astype(np.float16)
            self.memory.err[batch["envs"], batch["idx"][:, 0]] = e0
            pv = torch.stack(preds, 1)
            tv = view[:, 1:]
            m = mask.bool().unsqueeze(-1).expand_as(tv)
            prev = view[:, :-1]
            ball = (tv == BALL) & m
            changed = (tv != prev) & m
            # ball localization: when the ball is visible now and next step, is the most ball-like cell right?
            pb = torch.stack(pball, 1)                                        # (b, T, N) ball logits
            both = (tv == BALL).any(-1) & (prev == BALL).any(-1) & mask.bool()
            loc_hit = (pb.argmax(-1) == (tv == BALL).float().argmax(-1)) & both
            if self.text:
                extra["word_acc"] = _word_accuracy(words)
            # copy baseline: "the next view equals this view, shifted by my own movement"
            act = batch["action"][:, :-1]
            bumped_next = body[:, 1:, -2] > 0.5
            shift = torch.from_numpy(ACTIONS)[act] * (~bumped_next).unsqueeze(-1).long()  # (b, T, 2)
            v = int(round(self.N ** 0.5))
            pv5 = prev.view(b, T1 - 1, v, v)
            copy = pv5.clone()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    sel = (shift[..., 0] == dy) & (shift[..., 1] == dx)
                    if sel.any() and (dy or dx):
                        rolled = torch.roll(pv5, shifts=(-dy, -dx), dims=(2, 3))
                        copy[sel] = rolled[sel]
            copy = copy.view(b, T1 - 1, -1)
            extra["copy_acc"] = ((copy == tv) & m).sum().item() / max(m.sum().item(), 1)
            return {"wm_loss": loss.item(), **extra,
                    "cell_acc": ((pv == tv) & m).sum().item() / max(m.sum().item(), 1),
                    "ball_loc": loc_hit.sum().item() / max(both.sum().item(), 1),
                    "changed_acc": ((pv == tv) & changed).sum().item() / max(changed.sum().item(), 1)}

    def sleep(self):
        """Replay surprising memories into the cortex, then checkpoint."""
        t = time.time()
        stats = None
        for _ in range(self.cfg.memory.sleep_updates):
            stats = self.learn_world(batch_size=self.cfg.cortex.batch * 2, prioritized=True) or stats
        self.sleeps += 1
        self.save()
        self.log({"event": "sleep", "sleep_s": round(time.time() - t, 1), **(stats or {})})

    # --------------------------------------------------------------- acting
    @torch.inference_mode()
    def _sense(self):
        p = self.ips(self.obs, self.last_action, self.info)
        feats, sal = _percept_tensors(p)
        cx = self.brain.cortex
        cx.eval()
        h_prev = self.h
        z = cx.encode(feats, sal)
        self.h = cx.step(z, self.h)
        cx.train()
        return p, feats, sal, z.clone(), h_prev

    @torch.no_grad()
    def _feel(self, roll):
        """Batched innate evaluation of a finished rollout: prediction errors -> drives -> rewards."""
        cx, ox = self.brain.cortex, self.old_cortex
        T, B = len(roll["a"]), self.cfg.life.n_envs
        A = torch.stack(roll["a"])                                   # (T,B)
        Hs = torch.stack(roll["h"])                                  # (T,B,H)
        tgt_view = torch.from_numpy(np.stack(roll["next_view"]).reshape(T, B, -1))
        tb = torch.zeros(T, B, self.ips.body.feat_dim)
        tb[..., 0] = torch.from_numpy(np.stack(roll["next_energy"]))
        tb[..., -2] = torch.from_numpy(np.stack(roll["bumped"]).astype(np.float32))
        tb[..., -1] = torch.from_numpy(np.stack(roll["ate"]).astype(np.float32))
        tgt = (tgt_view.flatten(0, 1), tb.flatten(0, 1))
        if self.text:
            tgt = tgt + (torch.from_numpy(np.stack(roll["next_utter"]).astype(np.int64)).flatten(0, 1),)
        e_now = cx.error(cx.predict(Hs.flatten(0, 1), A.flatten()), tgt, reduce=False).view(T, B).numpy()
        if self.cfg.life.curiosity:
            ox.eval()
            names = roll["feats"][0].keys()
            fe = {k: torch.cat([f[k] for f in roll["feats"]]) for k in names}
            sa = {k: torch.cat([f[k] for f in roll["sal"]]) for k in names}
            zo = ox.encode(fe, sa).view(T, B, -1)
            ho, hs = self.h_old, []
            for t in range(T):
                ho = ox.step(zo[t], ho)
                hs.append(ho)
            self.h_old = ho
            e_old = ox.error(ox.predict(torch.cat(hs), A.flatten()), tgt, reduce=False).view(T, B).numpy()
        else:
            e_old = e_now
        R = []
        comps = {k: 0.0 for k in ("novelty", "progress", "surprise", "homeostasis")}
        for t in range(T):
            reset = roll["reset_next"][t]
            en, eo = np.where(reset, 0.0, e_now[t]), np.where(reset, 0.0, e_old[t])
            r, comp = self.innate.reward(roll["next_view"][t], roll["next_energy"][t], roll["died"][t], en, eo,
                                         roll["bumped"][t], roll["new_map"][t])
            R.append(torch.from_numpy(r))
            self.memory.err[:, roll["mem_pos"][t]] = en.astype(np.float16)
            self.memory.rew[:, roll["mem_pos"][t]] = r.astype(np.float16)
            for k in comps:
                comps[k] += float(comp[k].mean()) / T
        comps["err"] = float(e_now.mean())
        comps["reward"] = float(np.mean([r.mean().item() for r in R]))
        return torch.stack(R), comps

    def live(self, steps: int | None = None):
        if self.planner is not None:
            return self.live_plan(steps)
        L, P = self.cfg.life, self.cfg.policy
        steps = steps or L.total_steps
        self.log_f = open(self.dir / "metrics.jsonl", "a")
        B = L.n_envs
        keys = ("x", "bias", "a", "ent_w", "h", "feats", "sal", "next_view", "next_energy", "died", "reset_next",
                "bumped", "ate", "mem_pos", "new_map", "next_utter")
        roll = {k: [] for k in keys}
        acc_keys = ("reward", "novelty", "progress", "surprise", "homeostasis", "err", "ate", "died", "bumped")
        acc = {k: 0.0 for k in acc_keys}
        n_roll = n_step = 0
        wm_stats = {}
        t0 = time.time()
        end = self.steps + steps
        while self.steps < end:
            p, feats, sal, z, h_prev = self._sense()
            reset_now = (self.info["died"] | self.info["new_map"]) if self.info else np.ones(B, bool)
            x = self.brain.policy_input(self.h, z, p)

            # --- feel + learn when a rollout is complete
            if len(roll["a"]) == P.rollout:
                R, comps = self._feel(roll)
                self._update_policy(roll, R, x)
                for _ in range(L.wm_updates_per_rollout):
                    wm_stats = self.learn_world() or wm_stats
                if self.cfg.cortex.imagine and getattr(self, "_dream_starts", None) is not None:
                    wm_stats.update(self.dream())
                for k, v in comps.items():
                    acc[k] += v
                n_roll += 1
                roll = {k: [] for k in keys}

            # --- act
            bias = torch.from_numpy(self.innate.reflex_bias(self.obs["view"], self.obs["energy"]))
            with torch.no_grad():
                logits, _ = self.brain.policy(x, bias)
                a = torch.distributions.Categorical(logits=logits).sample()
            ent_w = P.entropy * (1.0 + self.cfg.innate.boredom_entropy_boost * self.innate.boredom())

            # --- remember
            gm = p.modalities
            roll["mem_pos"].append(self.memory.ptr)
            self.memory.add(self.obs["view"], gm["grid"].salience.numpy().astype(np.uint8),
                            gm["body"].features[:, 0].numpy(), gm["body"].salience.numpy().astype(np.uint8),
                            a.numpy(), reset_now, h_prev.numpy(), utter=self.obs.get("utter"))

            # --- world moves on
            self.last_action = a.numpy()
            self.obs, self.info = self.world.step(self.last_action)
            self.steps += 1
            for k, v in (("x", x), ("bias", bias), ("a", a), ("ent_w", torch.from_numpy(ent_w.astype(np.float32))),
                         ("h", self.h), ("feats", feats), ("sal", sal), ("next_view", self.obs["view"]),
                         ("next_energy", self.obs["energy"].copy()), ("died", self.info["died"]),
                         ("next_utter", self.obs.get("utter")),
                         ("reset_next", self.info["died"] | self.info["new_map"]),
                         ("bumped", self.info["bumped"]), ("ate", self.info["ate"]), ("new_map", self.info["new_map"])):
                roll[k].append(v)
            for k in ("ate", "died", "bumped"):
                acc[k] += float(self.info[k].mean())
            n_step += 1

            if self.steps % L.log_every == 0 and n_roll:
                dt = time.time() - t0
                rec = {"event": "log", "steps": self.steps, "sps": round(L.log_every * B / dt),
                       **{k: round(acc[k] / n_roll, 4) for k in acc_keys[:6]},
                       **{k: round(acc[k] / n_step * 1000, 2) for k in ("ate", "died", "bumped")},
                       **{k: round(v, 4) for k, v in wm_stats.items()},
                       **{k: round(v, 4) for k, v in getattr(self, "pi_stats", {}).items()},
                       **({"gate": round(self.brain.policy.gate.item(), 3)} if hasattr(self.brain.policy, "gate") else {}),
                       "boredom": round(float(self.innate.boredom().mean()), 3),
                       "reflex": round(self.cfg.innate.reflex_strength * 0.5 ** (self.innate.age / self.cfg.innate.reflex_halflife), 3),
                       "rss_mb": round(self.guard.rss_mb()), "free_mb": round(self.guard.free_mb())}
                self.log(rec)
                acc = {k: 0.0 for k in acc}; n_roll = n_step = 0; t0 = time.time()
                if not self.guard.ok():
                    self.log({"event": "memory_guard_stop", "free_mb": self.guard.free_mb()})
                    self.save()
                    return "memory_guard"
            if self.steps % self.cfg.memory.sleep_every == 0:
                self.sleep()
                if self.eval_hook and not L.eval_every:
                    self.eval_hook(self)
                t0 = time.time()
            if L.eval_every and self.steps % L.eval_every == 0 and self.eval_hook:
                self.eval_hook(self)
                t0 = time.time()
        self.save()
        return "done"

    def live_plan(self, steps: int | None = None):
        """Life without reinforcement learning: sense -> plan with the cortex on innate drives -> act -> learn
        to predict (self-supervised). No rewards, no value function, no policy gradient."""
        L = self.cfg.life
        steps = steps or L.total_steps
        self.log_f = open(self.dir / "metrics.jsonl", "a")
        B = L.n_envs
        acc = {k: 0.0 for k in ("ate", "died", "bumped", "planned")}
        n_step, wm_stats, t0 = 0, {}, time.time()
        cpu0 = time.process_time()
        end = self.steps + steps
        envs = np.arange(B)
        while self.steps < end:
            p, feats, sal, z, h_prev = self._sense()
            reset_now = (self.info["died"] | self.info["new_map"]) if self.info else np.ones(B, bool)
            self._place_update(self.planner.places, self.obs, self.info, getattr(self, "last_action", None), envs)
            bias = self.innate.reflex_bias(self.obs["view"], self.obs["energy"])
            a, deliberated = self._choose(p, bias)
            acc["planned"] += float(deliberated.mean())
            gm = p.modalities
            self.memory.add(self.obs["view"], gm["grid"].salience.numpy().astype(np.uint8),
                            gm["body"].features[:, 0].numpy(), gm["body"].salience.numpy().astype(np.uint8),
                            a, reset_now, h_prev.numpy(), utter=self.obs.get("utter"))
            self.last_action = a
            self.obs, self.info = self.world.step(a)
            self.steps += 1
            self.innate.age += 1
            for k in ("ate", "died", "bumped"):
                acc[k] += float(self.info[k].mean())
            n_step += 1
            if self.steps % self.cfg.policy.rollout == 0:
                for _ in range(L.wm_updates_per_rollout):
                    wm_stats = self.learn_world() or wm_stats
                if self.brain.habit is not None:
                    wm_stats.update(self._train_habit())
            if self.steps % L.log_every == 0:
                dt = time.time() - t0
                rec = {"event": "log", "steps": self.steps, "sps": round(L.log_every * B / dt),
                       "cpu_s": round(time.process_time() - cpu0, 1),
                       **{k: round(acc[k] / n_step * 1000, 2) for k in ("ate", "died", "bumped")},
                       "planned": round(acc["planned"] / n_step, 3),
                       **{k: round(v, 4) for k, v in wm_stats.items()},
                       "rss_mb": round(self.guard.rss_mb()), "free_mb": round(self.guard.free_mb())}
                self.log(rec)
                acc = {k: 0.0 for k in acc}; n_step = 0; t0 = time.time()
                if not self.guard.ok():
                    self.log({"event": "memory_guard_stop", "free_mb": self.guard.free_mb()})
                    self.save()
                    return "memory_guard"
            if self.steps % self.cfg.memory.sleep_every == 0:
                self.sleep()
                if self.eval_hook and not L.eval_every:
                    self.eval_hook(self)
                t0 = time.time()
            if L.eval_every and self.steps % L.eval_every == 0 and self.eval_hook:
                self.eval_hook(self)
                t0 = time.time()
        self.save()
        return "done"

    def _place_update(self, places, obs, info, last_action, envs):
        P = self.cfg.policy
        if info is not None:
            if P.path_integration and last_action is not None:
                places.move(last_action, info["bumped"])
            lost = info["new_map"] | (info["died"] if P.path_integration else False)   # fainting: odometry lost
            if lost.any():
                places.new_home(lost)
        if P.path_integration:
            places.visit_pos(envs)
            if P.w_food_memory:
                places.see_food(obs["view"], envs)
        else:
            places.visit(obs["view"].reshape(len(envs), -1), envs, P.mask_ball)

    def _choose(self, p, bias):
        """System 1 / System 2: the habit acts when confident; the planner deliberates otherwise and teaches it."""
        P, B = self.cfg.policy, self.cfg.life.n_envs
        hb = self.brain.habit
        if hb is None:
            a, _ = self.planner.act(self.brain.cortex, self.h, self.obs["energy"], bias)
            return a, np.ones(B, bool)
        raw = torch.cat([t.features.flatten(1) for k, t in p.modalities.items() if k != "text"], -1)
        if P.path_integration:
            raw = torch.cat([raw, torch.from_numpy(self.planner.places.neighbor_novelty(np.arange(B))).float()], -1)
        with torch.no_grad():
            probs = hb(raw).softmax(-1)
        conf, a_h = probs.max(-1)
        deliberate = (conf.numpy() < P.habit_conf) | (self.rng.random(B) < P.plan_prob)
        a = a_h.numpy().copy()
        if deliberate.any():
            idx = np.nonzero(deliberate)[0]
            a_p, score = self.planner.act(self.brain.cortex, self.h[idx], self.obs["energy"][idx], bias[idx],
                                          env_idx=idx)
            a[idx] = a_p
            # imitate the planner's whole preference, not its one noisy sample
            self.habit_buf.append((raw[idx], torch.softmax(score / P.plan_temp, -1)))
        return a, deliberate

    def _train_habit(self):
        if not self.habit_buf:
            return {}
        X = torch.cat([x for x, _ in self.habit_buf]); Y = torch.cat([y for _, y in self.habit_buf])
        self.habit_buf = []
        for _ in range(2):
            loss = F.cross_entropy(self.brain.habit(X), Y)   # soft targets
            self.opt_habit.zero_grad(); loss.backward(); self.opt_habit.step()
        with torch.no_grad():
            pr = self.brain.habit(X).softmax(-1)
            agree = (pr.argmax(-1) == Y.argmax(-1)).float().mean().item()
            conf = pr.max(-1).values.mean().item()
            tgt_conf = Y.max(-1).values.mean().item()
        return {"habit_loss": round(loss.item(), 4), "habit_agree": round(agree, 3),
                "habit_conf": round(conf, 3), "planner_conf": round(tgt_conf, 3)}

    def _update_policy(self, roll, R, x_last):
        P = self.cfg.policy
        X = torch.stack(roll["x"])                 # (T, B, D)
        bias = torch.stack(roll["bias"])
        A = torch.stack(roll["a"])
        W = torch.stack(roll["ent_w"])
        with torch.no_grad():
            _, V = self.brain.policy(X, bias)
            _, v_last = self.brain.policy(x_last, None)
            adv, ret = gae(R, V, v_last, P.gamma, P.lam)
        loss, st = a2c_loss(self.brain.policy, X.flatten(0, 1), bias.flatten(0, 1), A.flatten(),
                            adv.flatten(), ret.flatten(), W.flatten(), P.value_coef)
        self.opt_pi.zero_grad()
        loss.backward()
        self._clip_policy()
        self.opt_pi.step()
        self.pi_stats = st

    def _clip_policy(self):
        pol = self.brain.policy
        actor = [p for n, p in pol.named_parameters() if not n.startswith(("vbody", "v."))]
        torch.nn.utils.clip_grad_norm_(actor, 1.0)
        torch.nn.utils.clip_grad_norm_(list(pol.vbody.parameters()) + list(pol.v.parameters()), 10.0)

    def dream(self) -> dict:
        """Phase 5: train the policy on imagined futures rolled out inside the cortex."""
        c, P = self.cfg.cortex, self.cfg.policy
        assert not P.fast_path, "dreaming with the fast pathway needs imagined percepts (not implemented)"
        h, z = self._dream_starts
        idx = torch.randperm(h.shape[0])[: c.imagine_starts]
        h, z = h[idx], z[idx]
        cx = self.brain.cortex
        xs, acts, rews = [], [], []
        with torch.no_grad():
            for _ in range(c.horizon):
                x = torch.cat([h, z], -1)
                logits, _ = self.brain.policy(x)
                a = torch.distributions.Categorical(logits=logits).sample()
                z, r = cx.imagine_step(h, a)
                h = cx.step(z, h)
                xs.append(x); acts.append(a); rews.append(r)
            x_last = torch.cat([h, z], -1)
            X, A, R = torch.stack(xs), torch.stack(acts), torch.stack(rews)
            _, V = self.brain.policy(X)
            _, v_last = self.brain.policy(x_last)
            adv, ret = gae(R, V, v_last, P.gamma, P.lam)
        ent_w = torch.full((X.shape[0] * X.shape[1],), P.entropy)
        loss, st = a2c_loss(self.brain.policy, X.flatten(0, 1), None, A.flatten(), adv.flatten(), ret.flatten(),
                            ent_w, P.value_coef)
        self.opt_pi.zero_grad()
        (P.imagine_coef * loss).backward()
        self._clip_policy()
        self.opt_pi.step()
        return {"dream_reward": round(R.mean().item(), 4)}

    def log(self, rec: dict):
        rec = {"t": round(time.time()), **rec}
        line = json.dumps(rec, default=float)
        print(line, flush=True)
        if self.log_f:
            self.log_f.write(line + "\n")
            self.log_f.flush()


class UltronAgent:
    """Frozen view of Ultron's brain for milestone evaluation (no learning, own senses)."""
    name = "ultron"

    def __init__(self, ultron: Ultron, greedy: bool = False):
        self.u = ultron
        self.greedy = greedy

    def reset(self, n):
        self.n = n
        self.ips = IPS(self.u.cfg.world, n)
        self.planner = Planner(self.u.cfg.policy, n, seed=123) if self.u.planner is not None else None
        self.h = torch.zeros(n, self.u.brain.cortex.state_dim)
        self.last = np.zeros(n, np.int64)
        self.prev_obs = None

    @torch.no_grad()
    def act(self, obs, info=None):
        p = self.ips(obs, self.last, info)
        feats, sal = _percept_tensors(p)
        cx = self.u.brain.cortex
        z = cx.encode(feats, sal)
        self.h = cx.step(z, self.h)
        if self.planner is not None:
            self.u._place_update(self.planner.places, obs, info, self.last, np.arange(self.n))
            rb = self.u.innate.reflex_bias(obs["view"], obs["energy"])
            self.last, _ = self.planner.act(cx, self.h, obs["energy"], rb)
            return self.last
        bias = torch.from_numpy(self.u.innate.reflex_bias(obs["view"], obs["energy"]))
        logits, _ = self.u.brain.policy(self.u.brain.policy_input(self.h, z, p), bias)
        a = logits.argmax(-1) if self.greedy else torch.distributions.Categorical(logits=logits).sample()
        self.last = a.numpy()
        return self.last
