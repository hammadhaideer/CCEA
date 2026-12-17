"""Protocol 29 addendum (2026-11-26 03:30): two further published mechanisms, same inputs, encoders, optimiser, folds,
LR selection and bootstrap as fusion_baselines.py (imported unchanged).
  MISA   Hazarika et al. 2020: per-modality shared projection (one map for all modalities) and private projections;
         loss = BCE(head([s_T,s_A,s_V,p_T,p_A,p_V])) + 1.0*CMD(shared, pairwise, moments 1-5)
                + 0.3*difference loss (||S_m^T P_m||_F^2 per modality) + 1.0*reconstruction (MSE of decoder(s_m+p_m) to h_m).
         Weights fixed in advance (not tuned).
  GBLEND Wang, Tran, Feiszli 2020 (Gradient-Blending, offline): late-fusion backbone with per-modality heads and a fused
         head; loss = sum_k w_k L_k over {T,A,V,fused}. w_k proportional to G_k / O_k^2 estimated on the e10 inner split 0
         of each outer fold (G: validation-loss decrease; O: change of the validation-train loss gap, after the shared
         number of epochs, floored at 0.01 before squaring), normalised to sum 1 (rev. 1).
Usage: fusion_baselines2.py TABLE SPLIT TEXT LABELS OUT"""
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
import fusion_baselines as FB  # noqa: E402

bce = nn.functional.binary_cross_entropy_with_logits
O_FLOOR = 0.01  # G-Blend overfitting floor (rev.1): bounds the weight ratio; uniform weights if all w are 0/non-finite


class MISA(nn.Module):
    def __init__(self, dims):
        super().__init__()
        H = FB.H
        self.enc = nn.ModuleList([FB.Enc(d) for d in dims])
        self.shared = nn.Sequential(nn.Linear(H, H), nn.Sigmoid())
        self.private = nn.ModuleList([nn.Sequential(nn.Linear(H, H), nn.Sigmoid()) for _ in dims])
        self.dec = nn.ModuleList([nn.Linear(H, H) for _ in dims])
        self.head = nn.Sequential(nn.Linear(6 * H, H), nn.ReLU(), nn.Dropout(0.3), nn.Linear(H, 1))

    def forward(self, xs):
        hs = [e(x) for e, x in zip(self.enc, xs)]
        s = [self.shared(h) for h in hs]
        p = [pr(h) for pr, h in zip(self.private, hs)]
        return self.head(torch.cat(s + p, 1))[:, 0], hs, s, p


def cmd(a, b, K=5):
    ma, mb = a.mean(0), b.mean(0)
    out = (ma - mb).norm()
    ca, cb = a - ma, b - mb
    for k in range(2, K + 1):
        out = out + (ca.pow(k).mean(0) - cb.pow(k).mean(0)).norm()
    return out


def diff_loss(s, p):
    s = s - s.mean(0)
    p = p - p.mean(0)
    s = s / (s.norm(dim=1, keepdim=True) + 1e-6)
    p = p / (p.norm(dim=1, keepdim=True) + 1e-6)
    return (s.t() @ p).pow(2).mean()


class GB(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.enc = nn.ModuleList([FB.Enc(d) for d in dims])
        self.heads = nn.ModuleList([nn.Linear(FB.H, 1) for _ in dims])
        self.fused = nn.Linear(3 * FB.H, 1)

    def forward(self, xs):
        hs = [e(x) for e, x in zip(self.enc, xs)]
        outs = [hd(h)[:, 0] for hd, h in zip(self.heads, hs)] + [self.fused(torch.cat(hs, 1))[:, 0]]
        return outs


def _batches(n, rng):
    return np.array_split(rng.permutation(n), max(1, n // FB.BS))


def train_misa(X, Y, lr, seed, dev):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = MISA([x.shape[1] for x in X]).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=FB.WD)
    for _ in range(FB.EPOCHS):
        m.train()
        for b in _batches(len(Y), rng):
            s_, hs, s, p = m([x[b] for x in X])
            loss = bce(s_, Y[b])
            loss = loss + 1.0 * (cmd(s[0], s[1]) + cmd(s[0], s[2]) + cmd(s[1], s[2])) / 3
            loss = loss + 0.3 * sum(diff_loss(si, pi) for si, pi in zip(s, p)) / 3
            loss = loss + 1.0 * sum(nn.functional.mse_loss(d(si + pi), h.detach()) for d, si, pi, h in zip(m.dec, s, p, hs)) / 3
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()

    def score(Z):
        return m(Z)[0]
    return score


def gb_run(X, Y, Xv, Yv, lr, seed, dev, w=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = GB([x.shape[1] for x in X]).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=FB.WD)

    @torch.no_grad()
    def losses(Z, T):
        m.eval()
        return np.array([float(bce(o, T)) for o in m(Z)])

    l0 = (losses(X, Y), losses(Xv, Yv)) if Xv is not None else None
    wt = torch.tensor(w if w is not None else [0.25] * 4, dtype=torch.float32, device=dev)
    for _ in range(FB.EPOCHS):
        m.train()
        for b in _batches(len(Y), rng):
            outs = m([x[b] for x in X])
            loss = sum(wt[k] * bce(o, Y[b]) for k, o in enumerate(outs))
            opt.zero_grad()
            loss.backward()
            opt.step()
    if Xv is not None:
        (t0, v0), (t1, v1) = l0, (losses(X, Y), losses(Xv, Yv))
        G = np.maximum(v0 - v1, 1e-6)
        O = np.maximum((v1 - t1) - (v0 - t0), O_FLOOR)  # rev.1: floor fixed in advance, applied before squaring
        w = np.nan_to_num(G / O ** 2, nan=0.0, posinf=0.0)
        w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
        return m, w
    return m, None


def main():
    table, split, text, labels, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    os.chmod(out, 0o700)
    torch.set_num_threads(4)
    dev = "cuda"
    t = FB.R.load(SimpleNamespace(table=Path(table), split=Path(split), text_dir=Path(text), labels=Path(labels)))
    n = len(t.y)
    S = {m: {sd: np.full(n, np.nan) for sd in (1, 2, 3)} for m in ("MISA", "GBLEND")}
    C2 = np.full(n, np.nan)
    meta = {m: {} for m in S}
    T_ = lambda a: [torch.tensor(x, dtype=torch.float32, device=dev) for x in a]  # noqa: E731
    for f, inner, (tr, te) in FB.e10.fold_splits(t):
        C2[te] = FB.e10.fit_arm_fold(t, ("N", "T_b", "A", "V"), inner, (tr, te))[0]
        a, b = inner[0]
        Xa, Xb = (T_(z) for z in FB.blocks(t, a, b))
        Xtr, Xte = (T_(z) for z in FB.blocks(t, tr, te))
        Ya, Ytr = (torch.tensor(t.y[r], dtype=torch.float32, device=dev) for r in (a, tr))
        Yb = torch.tensor(t.y[b], dtype=torch.float32, device=dev)
        t0 = time.time()
        res = {}
        for lr in FB.LRS:
            fn = train_misa(Xa, Ya, lr, 1, dev)
            with torch.no_grad():
                res[lr] = FB.inner_w(t, b, fn(Xb).cpu().numpy().astype(float))
        lr = max(res, key=res.get)
        for sd in (1, 2, 3):
            fn = train_misa(Xtr, Ytr, lr, sd, dev)
            with torch.no_grad():
                S["MISA"][sd][te] = fn(Xte).cpu().numpy().astype(float)
        meta["MISA"][f] = dict(lr=lr, inner=res, seconds=time.time() - t0)
        t0 = time.time()
        res, wts = {}, {}
        for lr in FB.LRS:
            _, w = gb_run(Xa, Ya, Xb, Yb, lr, 1, dev)
            m, _ = gb_run(Xa, Ya, None, None, lr, 1, dev, w)
            m.eval()
            with torch.no_grad():
                res[lr] = FB.inner_w(t, b, m(Xb)[3].cpu().numpy().astype(float))
            wts[lr] = w.tolist()
        lr = max(res, key=res.get)
        for sd in (1, 2, 3):
            m, _ = gb_run(Xtr, Ytr, None, None, lr, sd, dev, wts[lr])
            m.eval()
            with torch.no_grad():
                S["GBLEND"][sd][te] = m(Xte)[3].cpu().numpy().astype(float)
        meta["GBLEND"][f] = dict(lr=lr, inner=res, weights=wts[lr], seconds=time.time() - t0)
        print("fold", f, {k: {kk: vv for kk, vv in v[f].items() if kk != "inner"} for k, v in meta.items()}, flush=True)
    pairs = FB.e11.Pairs(t.pid, t.y, t.duration)
    M = FB.cq.multiplicities(t, np.arange(n), FB.BOOT, FB.BSEED)

    def Wd(s):
        c, k = FB.cq.person_credit(pairs, s)
        return FB.cq.w_draws(c, k, M)

    ci = lambda d: dict(point=float(d[0]), ci95=[float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))])  # noqa: E731
    dc2 = Wd(C2)
    res = dict(protocol="29_FUSION_BASELINES_addendum", C2=ci(dc2), methods={})
    for m in S:
        d = [Wd(S[m][sd]) for sd in (1, 2, 3)]
        dm = np.mean(d, 0)
        res["methods"][m] = dict(W_seedmean=ci(dm), W_per_seed=[float(x[0]) for x in d],
                                 W_ensemble=ci(Wd(np.mean([S[m][sd] for sd in (1, 2, 3)], 0))), minus_C2=ci(dm - dc2),
                                 lr=[meta[m][f]["lr"] for f in sorted(meta[m])], seconds=float(sum(v["seconds"] for v in meta[m].values())),
                                 **({"weights": [meta[m][f]["weights"] for f in sorted(meta[m])]} if m == "GBLEND" else {}))
        print(m, round(res["methods"][m]["W_seedmean"]["point"], 4), res["methods"][m]["minus_C2"])
    json.dump(res, open(f"{out}/FUSION_BASELINES_ADD.json", "w"), indent=1)


if __name__ == "__main__":
    main()
