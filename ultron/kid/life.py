"""A childhood: live in the playroom, look at picture books, listen, learn by prediction. No RL anywhere.

Acting: a one-step planner over the learned world model, scored by hand-coded innate drives
    hunger x P(I eat)  - P(pain) - P(bump)
    + pull toward things worth touching, discounted by distance: hunger x P(it is food), and curiosity =
      the world model's own uncertainty about what touching that thing does (children explore by touching)
Learning: every step, one gradient step on a batch of remembered moments (world model + language + slowness).
Memory stores only what Ultron perceived (pixels quantized to 8 bits, heard words, own body), never world state.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch

from ultron.kid.mind import BODY, MAXLEN, Mind, Vocab, batch_tensors, geo_feats, losses
from ultron.kid.playroom import MOVES, N_ACT, N_OBJ, P, S, Playroom


@dataclass
class KidCfg:
    B: int = 16
    capacity: int = 40000
    batch_w: int = 64
    batch_u: int = 64
    lr: float = 1e-3
    d: int = 64
    hid: int = 256
    wid: int = 256
    w_food: float = 3.0
    w_pain: float = 3.0
    w_bump: float = 0.5
    w_cur: float = 1.0
    temp: float = 0.25
    slow_weight: float = 0.5
    shuffle_grounding: bool = False   # control condition: words paired with random other moments
    seed: int = 0
    threads: int = 2


class Memory:
    def __init__(self, C):
        self.C, self.n, self.i = C, 0, 0
        self.a = dict(
            patches=np.zeros((C, S, P, P, 3), np.uint8), npatches=np.zeros((C, S, P, P, 3), np.uint8),
            present=np.zeros((C, S), bool), pointed=np.zeros((C, S), bool), same_next=np.zeros((C, S), bool),
            relpos=np.zeros((C, S, 2), np.int8), motion=np.zeros((C, S), np.int8), body=np.zeros((C, BODY), np.float16),
            action=np.zeros(C, np.int8), disp=np.zeros((C, S), np.int8), ev=np.zeros((C, 3), bool),
            ev_ok=np.zeros(C, bool), tokens=np.zeros((C, MAXLEN), np.int16), has_utt=np.zeros(C, bool))

    def add(self, rows: dict):
        k = len(rows["action"])
        idx = (self.i + np.arange(k)) % self.C
        for name, v in rows.items():
            self.a[name][idx] = v
        self.i = (self.i + k) % self.C
        self.n = min(self.C, self.n + k)

    def sample(self, k, rng, utt=False):
        pool = np.nonzero(self.a["has_utt"][: self.n])[0] if utt else self.n
        if utt and len(pool) == 0:
            return None
        idx = rng.choice(pool, k)
        return {name: v[idx] for name, v in self.a.items()}


def q8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


class Kid:
    def __init__(self, cfg: KidCfg, run: str | None = None):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        torch.set_num_threads(cfg.threads)
        self.rng = np.random.default_rng(cfg.seed)
        self.vocab = Vocab()
        self.mind = Mind(self.vocab, cfg.d, cfg.hid, cfg.wid)
        self.opt = torch.optim.Adam(self.mind.parameters(), lr=cfg.lr)
        self.world = Playroom(cfg.B, seed=cfg.seed, train=True)
        self.mem = Memory(cfg.capacity)
        self.steps = 0
        self.stats = dict(words=0, utterances=0, ate=0, pain=0, bump=0, faint=0)
        self.cpu = 0.0
        self.run = Path(run) if run else None
        if self.run and (self.run / "mind.pt").exists():
            self.load()

    # ---------------- acting ----------------
    @torch.no_grad()
    def act(self, obs):
        c = self.cfg
        m = self.mind
        Bn = len(obs["body"])
        e = m.encode(torch.from_numpy(obs["patches"]))
        present = torch.from_numpy(obs["present"]).float()
        book = torch.from_numpy(obs["body"][:, 5])
        geo = geo_feats(obs["relpos"], obs["motion"])
        # outcomes of each of my 5 actions, from the world model
        eA = e.repeat_interleave(N_ACT, 0)
        _, ev = m.wm_logits(eA, geo.repeat_interleave(N_ACT, 0), torch.arange(N_ACT).repeat(Bn), book.repeat_interleave(N_ACT))
        l_some, _ = m.event_logp(ev, present.repeat_interleave(N_ACT, 0))
        p = l_some.exp().view(Bn, N_ACT, 3)
        # what touching each thing would do (pretend it is just above me and I step up)
        rp = np.zeros_like(obs["relpos"]); rp[..., 0] = -1
        _, evt = m.wm_logits(e, geo_feats(rp, obs["motion"]), torch.ones(Bn, dtype=torch.long), book)
        pt = evt.sigmoid()
        unc = -(pt * pt.clamp(min=1e-6).log() + (1 - pt) * (1 - pt).clamp(min=1e-6).log()).sum(-1)   # (B,S)
        energy = torch.from_numpy(obs["body"][:, 0])
        hunger = ((0.8 - energy) / 0.8).clamp(0, 1)
        value = c.w_food * hunger[:, None] * pt[..., 0] + c.w_cur * unc
        value = value * present
        value[:, N_OBJ:] = 0
        rel = torch.from_numpy(obs["relpos"]).float()                                   # (B,S,2)
        dist = (rel[:, None] - torch.from_numpy(MOVES).float()[None, :, None]).abs().sum(-1)  # (B,5,S)
        pull = (value[:, None] / (1 + dist)).max(-1).values
        score = c.w_food * hunger[:, None] * p[..., 0] - c.w_pain * p[..., 1] - c.w_bump * p[..., 2] + pull
        probs = torch.softmax(score / c.temp, -1)
        return torch.multinomial(probs, 1).squeeze(-1).numpy()

    # ---------------- remembering ----------------
    def transitions(self, o, a, n):
        cut = n["cut"]
        disp = np.full(o["present"].shape, -1, np.int8)
        cont = o["present"] & ~cut[:, None]
        disp[cont & n["same"]] = n["motion"][cont & n["same"]]
        vanished = cont & ~n["present"]
        vanished[:, N_OBJ:] = False
        disp[vanished] = 5
        toks = self.vocab.batch([u or "" for u in o["utter"]])
        has = np.array([u is not None for u in o["utter"]])
        return dict(patches=q8(o["patches"]), npatches=q8(n["patches"]), present=o["present"], pointed=o["pointed"],
                    same_next=n["same"] & ~cut[:, None], relpos=o["relpos"].astype(np.int8),
                    motion=o["motion"].astype(np.int8), body=o["body"].astype(np.float16), action=a.astype(np.int8),
                    disp=disp, ev=n["body"][:, 1:4] > 0.5, ev_ok=~cut & (o["body"][:, 5] < 0.5),
                    tokens=toks, has_utt=has)

    # ---------------- learning ----------------
    def update(self):
        c = self.cfg
        w = self.mem.sample(c.batch_w, self.rng)
        u = self.mem.sample(c.batch_u, self.rng, utt=True)
        L = losses(self.mind, batch_tensors(w), batch_tensors(u) if u is not None else None, c.shuffle_grounding)
        loss = L["wm_disp"] + L["wm_event"] + c.slow_weight * L.get("slow", 0) + L.get("lang", 0)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.mind.parameters(), 1.0)
        self.opt.step()
        return {k: float(v.detach()) for k, v in L.items()}

    def live(self, steps, log_every=500, save_every=5000, budget_s=None):
        obs = self.world.observe()
        t0 = time.process_time()
        acc, nacc = {}, 0
        win = dict(ate=0, pain=0, bump=0, faint=0)
        while steps > 0:
            a = self.act(obs)
            nxt = self.world.step(a)
            self.mem.add(self.transitions(obs, a, nxt))
            for u in obs["utter"]:
                if u:
                    self.stats["utterances"] += 1
                    self.stats["words"] += len(u.split())
            room = nxt["body"][:, 5] < 0.5
            for j, k in enumerate(("ate", "pain", "bump", "faint")):
                v = int((nxt["body"][:, 1 + j] > 0.5)[room].sum())
                self.stats[k] += v; win[k] += v
            obs = nxt
            if self.mem.n >= 512:
                for k, v in self.update().items():
                    acc[k] = acc.get(k, 0) + v
                nacc += 1
            self.steps += 1
            steps -= 1
            if self.steps % log_every == 0:
                self.cpu += time.process_time() - t0; t0 = time.process_time()
                per = 1000 / (log_every * self.cfg.B)
                self.log({"steps": self.steps, "cpu_s": round(self.cpu, 1), "words_heard": self.stats["words"],
                          **{k: round(v / max(nacc, 1), 4) for k, v in acc.items()},
                          **{f"{k}_per1k": round(v * per, 2) for k, v in win.items()}})
                acc, nacc = {}, 0
                win = dict(ate=0, pain=0, bump=0, faint=0)
                if budget_s and self.cpu > budget_s:
                    break
            if self.run and self.steps % save_every == 0:
                self.save()
        if self.run:
            self.save()

    # ---------------- persistence ----------------
    def log(self, d):
        line = json.dumps(d)
        print(line, flush=True)
        if self.run:
            self.run.mkdir(parents=True, exist_ok=True)
            with open(self.run / "log.jsonl", "a") as f:
                f.write(line + "\n")

    def save(self):
        self.run.mkdir(parents=True, exist_ok=True)
        tmp = self.run / "mind.pt.tmp"
        torch.save({"mind": self.mind.state_dict(), "opt": self.opt.state_dict(), "steps": self.steps,
                    "stats": self.stats, "cpu": self.cpu, "cfg": asdict(self.cfg)}, tmp)
        tmp.replace(self.run / "mind.pt")

    def load(self):
        ck = torch.load(self.run / "mind.pt", weights_only=False)
        self.mind.load_state_dict(ck["mind"])
        self.opt.load_state_dict(ck["opt"])
        self.steps, self.stats, self.cpu = ck["steps"], ck["stats"], ck["cpu"]


def load_mind(run: str) -> Mind:
    ck = torch.load(Path(run) / "mind.pt", weights_only=False)
    c = ck["cfg"]
    m = Mind(Vocab(), c["d"], c["hid"], c["wid"])
    m.load_state_dict(ck["mind"])
    m.eval()
    return m
