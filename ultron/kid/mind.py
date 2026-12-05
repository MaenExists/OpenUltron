"""Ultron's mind for the playroom: one object representation shared by a world model and a grounded language model.

Everything is learned by prediction (self-supervised). There are no rewards, no labels and no task-specific training:

  enc      pixels of a thing (7x7x3) -> e (d)            shaped by all three objectives below
  wm       (e, where it is, how it moved, my action) -> its next displacement, and the bodily events it causes
           (ate / pain / bump). Ultron feels an event but not which thing caused it, so events are explained by a
           noisy-OR over all things (causal attribution is learned).
  lm       P(heard words | referent). The referent is *latent*: any perceived thing, or "nothing here" (facts,
           questions about absent things, the body). Trained on the marginal likelihood
               log sum_o prior(o) P(words | o)
           which is cross-situational word learning with inferred speaker intent (Frank, Goodman & Tenenbaum 2009).
           The prior over referents is learned too, from innate social/attention cues (pointing, distance, motion).
  slow     temporal contrastive: the same tracked thing a moment later is the same, other things are not (CPC/slowness)

Abilities are *inferences* with this single model, never trained as tasks:
  point at "the purple ball"   argmax_o P(words | o)                          (comprehension = inverting production)
  "what is this?"              generate words after the question, conditioned on the thing
  answer "does a lion breathe?" pick the referent that best explains the question, then continue the sentence
  "what if I touch it?"        world model, for any thing, even ones only ever seen in picture books
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultron.kid import lexicon as L
from ultron.kid.playroom import N_ACT, N_OBJ, P, S

GEO = 2 + 1 + 5            # relpos/8, dist/8, motion one-hot
BODY = 6                   # energy, ate, pain, bump, faint, book
EV = 3                     # ate, pain, bump
MAXLEN = 16


class Vocab:
    def __init__(self):
        self.words = L.vocabulary()
        self.idx = {w: i for i, w in enumerate(self.words)}
        self.pad, self.bos, self.eos = 0, 1, 2

    def encode(self, s: str) -> list[int]:
        return [self.bos] + [self.idx[w] for w in s.split()] + [self.eos]

    def decode(self, ids) -> str:
        return " ".join(self.words[i] for i in ids if i > 2)

    def batch(self, texts):
        ids = [self.encode(t)[:MAXLEN] for t in texts]
        out = np.zeros((len(ids), MAXLEN), np.int64)
        for i, x in enumerate(ids):
            out[i, :len(x)] = x
        return out


def geo_feats(relpos, motion):
    """relpos (..., 2) float, motion (...) int -> (..., GEO)"""
    rp = torch.as_tensor(relpos, dtype=torch.float32)
    m = F.one_hot(torch.as_tensor(motion, dtype=torch.long), 5).float()
    return torch.cat([rp / 8, rp.abs().sum(-1, keepdim=True) / 8, m], -1)


class Mind(nn.Module):
    def __init__(self, vocab: Vocab, d=64, hid=256, wid=256):
        super().__init__()
        self.vocab = vocab
        V = len(vocab.words)
        self.d, self.hid = d, hid
        self.enc = nn.Sequential(nn.Linear(P * P * 3, wid), nn.GELU(), nn.Linear(wid, wid), nn.GELU(),
                                 nn.Linear(wid, d), nn.LayerNorm(d))
        self.wm = nn.Sequential(nn.Linear(d + GEO + N_ACT + 1, wid), nn.GELU(), nn.Linear(wid, wid), nn.GELU(),
                                nn.Linear(wid, 6 + EV))
        self.leak = nn.Parameter(torch.full((EV,), -4.0))
        rd = hid // 2   # readout width: where words meet referents
        self.ground = nn.Sequential(nn.Linear(d + GEO + BODY, hid), nn.GELU(), nn.Linear(hid, rd))
        self.null = nn.Sequential(nn.Linear(BODY, hid), nn.GELU(), nn.Linear(hid, rd))
        self.prior = nn.Sequential(nn.Linear(GEO + 1 + BODY, 32), nn.GELU(), nn.Linear(32, 1))
        self.prior_null = nn.Sequential(nn.Linear(BODY, 32), nn.GELU(), nn.Linear(32, 1))
        self.emb = nn.Embedding(V, 64)
        self.gru = nn.GRU(64, hid, batch_first=True)
        self.A = nn.Linear(hid, rd)
        self.out = nn.Linear(rd, V)
        self.proj = nn.Linear(d, 64)

    # ---------------- perception ----------------
    def encode(self, patches, present=None):
        """patches (..., S, 7, 7, 3) float in [0,1] (or uint8) -> e (..., S, d). With `present`, only real things
        are encoded (empty slots get zeros)."""
        x = torch.as_tensor(patches)
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        x = x.flatten(-3)
        if present is None:
            return self.enc(x)
        out = torch.zeros(*x.shape[:-1], self.d)
        out[present] = self.enc(x[present])
        return out

    # ---------------- world model ----------------
    def wm_logits(self, e, geo, action, book):
        """e (B,S,d), geo (B,S,GEO), action (B,) long, book (B,) -> disp (B,S,6), ev (B,S,3)"""
        Bn, Sn = e.shape[:2]
        a = F.one_hot(torch.as_tensor(action, dtype=torch.long), N_ACT).float()[:, None].expand(Bn, Sn, N_ACT)
        bk = torch.as_tensor(book, dtype=torch.float32).view(Bn, 1, 1).expand(Bn, Sn, 1)
        out = self.wm(torch.cat([e, geo, a, bk], -1))
        return out[..., :6], out[..., 6:]

    def event_logp(self, ev_logits, present):
        """noisy-OR: log P(no event) = log(1-leak) + sum_o log(1 - p_o)  -> returns (log p, log 1-p) (B, EV)"""
        l_none = F.logsigmoid(-self.leak) + (F.logsigmoid(-ev_logits) * present[..., None]).sum(1)
        l_some = torch.log(-torch.expm1(l_none.clamp(max=-1e-6)))
        return l_some, l_none

    # ---------------- language ----------------
    def contexts(self, e, geo, body):
        """-> ctx (B, S+1, hid): every perceived thing, then 'nothing here'"""
        Bn, Sn = e.shape[:2]
        bd = body[:, None].expand(Bn, Sn, BODY)
        c = self.ground(torch.cat([e, geo, bd], -1))
        return torch.cat([c, self.null(body)[:, None]], 1)

    def log_prior(self, geo, pointed, body, present):
        Bn, Sn = geo.shape[:2]
        bd = body[:, None].expand(Bn, Sn, BODY)
        lp = self.prior(torch.cat([geo, pointed[..., None].float(), bd], -1)).squeeze(-1)
        lp = lp.masked_fill(~present, -1e9)
        lp = torch.cat([lp, self.prior_null(body)], 1)
        return lp.log_softmax(-1)

    def lm_states(self, tokens):
        """tokens (U, T) with <bos> first -> per-position state (U, T-1, hid) predicting tokens[:,1:]"""
        s, _ = self.gru(self.emb(tokens[:, :-1]))
        return self.A(s)

    def seq_logp(self, tokens, ctx, start=1):
        """log P(tokens[start:] | ctx_k) for every candidate: tokens (U,T), ctx (U,K,hid) -> (U,K)"""
        T = int((tokens != 0).sum(1).max())
        tokens = tokens[:, :T]
        As = self.lm_states(tokens)                                          # (U, T-1, rd)
        tgt = tokens[:, 1:]
        mask = tgt != 0
        mask[:, : start - 1] = False
        ui, ti = mask.nonzero(as_tuple=True)                                 # only real word positions
        logits = self.out(torch.tanh(As[ui, ti][:, None] + ctx[ui]))         # (n, K, V)
        lp = logits.log_softmax(-1).gather(-1, tgt[ui, ti].view(-1, 1, 1).expand(-1, ctx.shape[1], 1)).squeeze(-1)
        return torch.zeros(len(tokens), ctx.shape[1]).index_add_(0, ui, lp)

    @torch.no_grad()
    def generate(self, prefix: str, ctx: torch.Tensor, max_new=8) -> str:
        """continue a sentence greedily given one referent context (hid,)"""
        ids = self.vocab.encode(prefix)[:-1]
        s, h = self.gru(self.emb(torch.tensor([ids])))
        out = []
        last = s[:, -1]
        for _ in range(max_new):
            logits = self.out(torch.tanh(self.A(last) + ctx))
            w = int(logits.argmax(-1))
            if w == self.vocab.eos:
                break
            out.append(w)
            s, h = self.gru(self.emb(torch.tensor([[w]])), h)
            last = s[:, -1]
        return self.vocab.decode(out)

    @torch.no_grad()
    def next_word_logp(self, prefix: str, ctx: torch.Tensor) -> torch.Tensor:
        ids = self.vocab.encode(prefix)[:-1]
        s, _ = self.gru(self.emb(torch.tensor([ids])))
        return self.out(torch.tanh(self.A(s[:, -1]) + ctx)).log_softmax(-1)[0]


def batch_tensors(b):
    """replay batch dict (numpy) -> tensors used by losses"""
    t = {}
    t["patches"] = torch.from_numpy(b["patches"])
    t["npatches"] = torch.from_numpy(b["npatches"])
    t["present"] = torch.from_numpy(b["present"])
    t["pointed"] = torch.from_numpy(b["pointed"])
    t["geo"] = geo_feats(b["relpos"].astype(np.float32), b["motion"])
    t["body"] = torch.from_numpy(b["body"].astype(np.float32))
    t["action"] = torch.from_numpy(b["action"].astype(np.int64))
    t["disp"] = torch.from_numpy(b["disp"].astype(np.int64))
    t["ev"] = torch.from_numpy(b["ev"].astype(np.float32))
    t["ev_ok"] = torch.from_numpy(b["ev_ok"])
    t["same_next"] = torch.from_numpy(b["same_next"])
    t["tokens"] = torch.from_numpy(b["tokens"].astype(np.int64))
    return t


def losses(mind: Mind, w: dict, u: dict | None, shuffle_grounding=False):
    """w: world-model batch, u: utterance batch (tensors from batch_tensors). Returns dict of scalar losses."""
    out = {}
    e = mind.encode(w["patches"], w["present"])
    disp, ev = mind.wm_logits(e, w["geo"], w["action"], w["body"][:, 5])
    ok = w["disp"] >= 0
    out["wm_disp"] = F.cross_entropy(disp[ok], w["disp"][ok]) if ok.any() else e.sum() * 0
    l_some, l_none = mind.event_logp(ev, w["present"].float())
    y = w["ev"]
    bce = -(y * l_some + (1 - y) * l_none)
    okv = w["ev_ok"].float()[:, None]
    out["wm_event"] = (bce * okv).sum() / okv.sum().clamp(min=1) / EV * 3   # sum over the 3 events
    # slowness: same thing a moment later (fresh sensor noise, maybe moved) vs everything else in the batch
    m = w["same_next"][:, :N_OBJ]
    if m.sum() > 4:
        a = F.normalize(mind.proj(e[:, :N_OBJ][m]), dim=-1)
        b = F.normalize(mind.proj(mind.encode(w["npatches"][:, :N_OBJ][m])), dim=-1)
        logits = a @ b.T / 0.1
        out["slow"] = F.cross_entropy(logits, torch.arange(len(a)))
    if u is not None:
        e = mind.encode(u["patches"], u["present"])
        geo, body, present, pointed = u["geo"], u["body"], u["present"], u["pointed"]
        if shuffle_grounding:   # control: words paired with the wrong moment of life
            perm = torch.randperm(len(e))
            e, geo, body, present, pointed = e[perm], geo[perm], body[perm], present[perm], pointed[perm]
        ctx = mind.contexts(e, geo, body)
        lp = mind.seq_logp(u["tokens"], ctx)
        mask = torch.cat([present, torch.ones(len(present), 1, dtype=torch.bool)], 1)
        lp = lp.masked_fill(~mask, -1e9)
        lprior = mind.log_prior(geo, pointed, body, present)
        n_words = (u["tokens"][:, 1:] != 0).sum().clamp(min=1)
        out["lang"] = -(torch.logsumexp(lprior + lp, -1)).sum() / n_words
    return out
