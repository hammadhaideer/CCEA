"""Published multimodal fusion / modality-balancing methods re-implemented on our frozen per-answer representations,
folds and metric (protocol 29). Aggregates only leave AutoDL.

Modalities: T = [N, T_b] (nuisance + Baichuan-13B), A = WavLM-Base+ mean+SD, V = CLIP ViT mean+SD; each block is
median-imputed and standardised on the training participants of the fold (e10.design). Shared backbone: per-modality
encoder Linear(d_m, 64)-ReLU-Dropout(.3). Shared training: Adam (wd 1e-4), 30 epochs, batch 128, BCE on the answer label.
Learning rate from {1e-3, 3e-4}: chosen on e10 inner split 0 (fit on its training part, person-averaged W on its
validation part, seed 1). Outer test scored with seeds 1-3. Methods ("-style": mechanism as described in the paper,
implemented for one binary logit and three modalities):
  EF-MLP     early fusion: concat encoders -> Linear(192,64)-ReLU-Linear(64,1)
  LATE       late fusion: sum of per-modality linear heads
  TFN        Zadeh et al. 2017: z = vec([h_T;1] (x) [h_A';1] (x) [h_V';1]) with h' = 16-d projections, MLP 64
  LMF        Liu et al. 2018: rank-4 modality-specific factors, output 16, Linear(16,1)
  OGMGE      Peng et al. 2022: late-fusion backbone; encoder grads of modality m scaled by 1 - tanh(a(rho_m - 1)) when
             rho_m > 1 (rho_m = true-class confidence of m / mean of others), plus Gaussian noise with the grad's std; a = .5
  PMR        Fan et al. 2023: class prototypes per modality (epoch-wise means of h_m); prototypical CE added for modalities
             with prototype-confidence ratio < 1, weight tanh(a(1/rho_m - 1)), a = .5
  AGM        Li et al. 2023: mono-modal responses by Shapley values over modality subsets (absent modality = zero embedding);
             encoder grads scaled by exp(-a (r_m - mean r)), r_m = running mean true-class response, a = .5
  RECON      Hua et al. 2024: alternating modality boosting; stage for m trains f_m on BCE(y, f_m + sg(F_-m)) minus
             lam * KL(Bern(sig F_-m) || Bern(sig f_m)) (reconcilement, Eq. 7), lam = .25, each stage followed by one
             global-rectification epoch on BCE(y, sum f); 10 rounds x 3 modalities x 3 epochs (rev. 1)
Usage: fusion_baselines.py TABLE SPLIT TEXT LABELS OUT [--methods ...]"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cerm_p1 as R  # noqa: E402
import cqi_p1 as cq  # noqa: E402
import e10_text_acoustic as e10  # noqa: E402
import e11_at_b1 as e11  # noqa: E402

METHODS = ("EF-MLP", "LATE", "TFN", "LMF", "OGMGE", "PMR", "AGM", "RECON")
LRS, EPOCHS, BS, H, WD, ALPHA, LAM = (1e-3, 3e-4), 30, 128, 64, 1e-4, 0.5, 0.25
MODS = (("N", "T_b"), ("A",), ("V",))
BOOT, BSEED = 10000, 20261150


class Enc(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, H), nn.ReLU(), nn.Dropout(0.3))

    def forward(self, x):
        return self.f(x)


class Model(nn.Module):
    def __init__(self, method, dims):
        super().__init__()
        self.m = method
        self.enc = nn.ModuleList([Enc(d) for d in dims])
        if method == "EF-MLP":
            self.head = nn.Sequential(nn.Linear(3 * H, H), nn.ReLU(), nn.Linear(H, 1))
        elif method in ("LATE", "OGMGE", "PMR", "AGM", "RECON"):
            self.heads = nn.ModuleList([nn.Linear(H, 1) for _ in dims])
        elif method == "TFN":
            self.proj = nn.ModuleList([nn.Identity(), nn.Linear(H, 16), nn.Linear(H, 16)])
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear((H + 1) * 17 * 17, H), nn.ReLU(), nn.Linear(H, 1))
        elif method == "LMF":
            self.fac = nn.ParameterList([nn.Parameter(torch.randn(4, H + 1, 16) * 0.05) for _ in dims])
            self.fw = nn.Parameter(torch.randn(1, 4) * 0.1)
            self.head = nn.Linear(16, 1)

    def parts(self, xs, mask=None):
        hs = [e(x) for e, x in zip(self.enc, xs)]
        if mask is not None:
            hs = [h * mk for h, mk in zip(hs, mask)]
        return hs

    def unimodal(self, hs):
        return [hd(h)[:, 0] for hd, h in zip(self.heads, hs)]

    def forward(self, xs, mask=None):
        hs = self.parts(xs, mask)
        if self.m == "EF-MLP":
            return self.head(torch.cat(hs, 1))[:, 0], hs
        if self.m == "TFN":
            one = torch.ones(hs[0].shape[0], 1, device=hs[0].device)
            z = [torch.cat([p(h), one], 1) for p, h in zip(self.proj, hs)]
            t = torch.einsum("bi,bj,bk->bijk", *z).flatten(1)
            return self.head(t)[:, 0], hs
        if self.m == "LMF":
            one = torch.ones(hs[0].shape[0], 1, device=hs[0].device)
            f = None
            for fac, h in zip(self.fac, hs):
                g = torch.einsum("bd,rdo->bro", torch.cat([h, one], 1), fac)
                f = g if f is None else f * g
            return self.head(torch.einsum("xr,bro->bo", self.fw, f))[:, 0], hs
        return sum(self.unimodal(hs)), hs


def conf(logit, y):
    p = torch.sigmoid(logit)
    return torch.where(y > 0.5, p, 1 - p)


def ratios(c):
    c = torch.stack([x.sum() for x in c])
    return torch.stack([c[m] / ((c.sum() - c[m]) / (len(c) - 1)).clamp_min(1e-8) for m in range(len(c))])


def scale_grads(model, coefs, noise=False):
    for enc, k in zip(model.enc, coefs):
        for p in enc.parameters():
            if p.grad is not None:
                p.grad.mul_(float(k))
                if noise:
                    p.grad.add_(torch.randn_like(p.grad) * p.grad.std())


def train(method, Xtr, y, lr, seed, dev):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = [torch.tensor(x, dtype=torch.float32, device=dev) for x in Xtr]
    Y = torch.tensor(y, dtype=torch.float32, device=dev)
    model = Model(method, [x.shape[1] for x in Xtr]).to(dev)
    bce = nn.functional.binary_cross_entropy_with_logits
    n = len(y)
    if method == "RECON":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WD)
        for _ in range(10):
            for m in range(3):
                for _ in range(3):
                    for b in np.array_split(rng.permutation(n), max(1, n // BS)):
                        hs = model.parts([x[b] for x in X])
                        f = model.unimodal(hs)
                        other = sum(f[k] for k in range(3) if k != m).detach()
                        pm, po = torch.sigmoid(f[m]).clamp(1e-6, 1 - 1e-6), torch.sigmoid(other).clamp(1e-6, 1 - 1e-6)
                        kl = po * torch.log(po / pm) + (1 - po) * torch.log((1 - po) / (1 - pm))  # KL(Phi_-k || phi_k), Eq. 7
                        loss = bce(f[m] + other, Y[b]) - LAM * kl.mean()
                        opt.zero_grad()
                        loss.backward()
                        for k in range(3):
                            if k != m:
                                for p in list(model.enc[k].parameters()) + list(model.heads[k].parameters()):
                                    p.grad = None
                        opt.step()
                for b in np.array_split(rng.permutation(n), max(1, n // BS)):  # global rectification stage (GRS)
                    s_, _ = model([x[b] for x in X])
                    opt.zero_grad()
                    bce(s_, Y[b]).backward()
                    opt.step()
        return model
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WD)
    run_r = None
    for ep in range(EPOCHS):
        if method == "PMR":
            with torch.no_grad():
                model.eval()
                hs = model.parts(X)
                protos = [torch.stack([h[Y == c].mean(0) for c in (0, 1)]) for h in hs]
                model.train()
        for b in np.array_split(rng.permutation(n), max(1, n // BS)):
            xb, yb = [x[b] for x in X], Y[b]
            s, hs = model(xb)
            loss = bce(s, yb)
            coefs = None
            if method == "OGMGE":
                r = ratios([conf(u, yb).detach() for u in model.unimodal(hs)])
                coefs = [1 - torch.tanh(ALPHA * (rm - 1)) if rm > 1 else torch.tensor(1.0) for rm in r]
            if method == "PMR":
                pl = [-torch.cdist(h, pr) for h, pr in zip(hs, protos)]  # (b, 2) prototype logits
                pc = [torch.softmax(z, 1).gather(1, yb.long()[:, None])[:, 0] for z in pl]
                r = ratios([c.detach() for c in pc])
                for m in range(3):
                    if r[m] < 1:
                        loss = loss + torch.tanh(ALPHA * (1 / r[m] - 1)) * nn.functional.cross_entropy(pl[m], yb.long())
            if method == "AGM":
                with torch.no_grad():
                    model.eval()  # coalition values without dropout noise
                    subsets = [(a, b_, c) for a in (0, 1) for b_ in (0, 1) for c in (0, 1)]
                    out = {}
                    for sub in subsets:
                        mk = [torch.tensor(float(v), device=dev) for v in sub]
                        out[sub] = conf(model(xb, mk)[0], yb).mean()
                    phi = torch.zeros(3, device=dev)
                    for m in range(3):
                        for sub in subsets:
                            if sub[m] == 0:
                                w_ = {0: 1 / 3, 1: 1 / 6, 2: 1 / 3}[sum(sub)]
                                withm = tuple(1 if k == m else sub[k] for k in range(3))
                                phi[m] += w_ * (out[withm] - out[sub])
                    run_r = phi if run_r is None else 0.9 * run_r + 0.1 * phi
                    model.train()
                coefs = list(torch.exp(-ALPHA * (run_r - run_r.mean())))
            opt.zero_grad()
            loss.backward()
            if coefs is not None:
                scale_grads(model, coefs, noise=(method == "OGMGE"))
            opt.step()
    return model


@torch.no_grad()
def score(model, Xte, dev):
    model.eval()
    return model([torch.tensor(x, dtype=torch.float32, device=dev) for x in Xte])[0].cpu().numpy().astype(float)


def blocks(t, tr, te):
    tr_parts, te_parts = [], []
    for mod in MODS:
        a, b = e10.design(t, mod, tr, te)
        tr_parts.append(a)
        te_parts.append(b)
    return tr_parts, te_parts


def inner_w(t, rows, s):
    pr = e11.Pairs(t.pid[rows], t.y[rows], t.duration[rows])
    c, k = cq.person_credit(pr, s)
    c, k = np.asarray(c, float), np.asarray(k, float)
    return float(np.mean(c[k > 0] / k[k > 0]))


def main():
    ap = argparse.ArgumentParser()
    for a in ("table", "split", "text_dir", "labels", "out"):
        ap.add_argument(a)
    ap.add_argument("--methods", default=",".join(METHODS))
    g = ap.parse_args()
    os.makedirs(g.out, exist_ok=True)
    os.chmod(g.out, 0o700)
    torch.set_num_threads(4)
    dev = "cuda"
    t = R.load(SimpleNamespace(table=Path(g.table), split=Path(g.split), text_dir=Path(g.text_dir), labels=Path(g.labels)))
    n = len(t.y)
    methods = g.methods.split(",")
    S = {m: {sd: np.full(n, np.nan) for sd in (1, 2, 3)} for m in methods}
    C2 = np.full(n, np.nan)
    meta = {m: {} for m in methods}
    for f, inner, (tr, te) in e10.fold_splits(t):
        C2[te] = e10.fit_arm_fold(t, ("N", "T_b", "A", "V"), inner, (tr, te))[0]
        a, b = inner[0]
        Xa, Xb = blocks(t, a, b)
        Xtr, Xte = blocks(t, tr, te)
        for m in methods:
            t0 = time.time()
            res = {lr: inner_w(t, b, score(train(m, Xa, t.y[a], lr, 1, dev), Xb, dev)) for lr in LRS}
            lr = max(res, key=res.get)
            for sd in (1, 2, 3):
                S[m][sd][te] = score(train(m, Xtr, t.y[tr], lr, sd, dev), Xte, dev)
            meta[m][f] = dict(lr=lr, inner=res, seconds=time.time() - t0)
            print("fold", f, m, meta[m][f], flush=True)
    pairs = e11.Pairs(t.pid, t.y, t.duration)
    M = cq.multiplicities(t, np.arange(n), BOOT, BSEED)

    def Wd(s):
        c, k = cq.person_credit(pairs, s)
        return cq.w_draws(c, k, M)

    ci = lambda d: dict(point=float(d[0]), ci95=[float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))])  # noqa: E731
    dc2 = Wd(C2)
    out = dict(protocol="29_FUSION_BASELINES", C2=ci(dc2), methods={})
    for m in methods:
        assert all(np.isfinite(S[m][sd]).all() for sd in (1, 2, 3))
        d = [Wd(S[m][sd]) for sd in (1, 2, 3)]
        dm = np.mean(d, 0)
        ens = Wd(np.mean([S[m][sd] for sd in (1, 2, 3)], 0))
        out["methods"][m] = dict(W_seedmean=ci(dm), W_per_seed=[float(x[0]) for x in d], W_ensemble=ci(ens),
                                 minus_C2=ci(dm - dc2), lr=[meta[m][f]["lr"] for f in sorted(meta[m])],
                                 seconds=float(sum(v["seconds"] for v in meta[m].values())))
    json.dump(out, open(f"{g.out}/FUSION_BASELINES.json", "w"), indent=1)
    for m, v in out["methods"].items():
        print(m, round(v["W_seedmean"]["point"], 4), v["W_seedmean"]["ci95"], "minus C2", round(v["minus_C2"]["point"], 4), v["minus_C2"]["ci95"])
    print("C2", out["C2"])


if __name__ == "__main__":
    main()
