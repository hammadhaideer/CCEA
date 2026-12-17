"""Protocol 29, addendum 2 (2026-11-26 08:05, before any outcome): four 2024 methods re-implemented on the same frozen
per-answer representations, folds, encoders, optimiser, epochs, batch size, learning-rate grid and inner selection as
fusion_baselines.py (imported: Enc, H, WD, EPOCHS, BS, LRS, blocks, inner_w, conf). Mechanisms follow the papers read in
full text on 2026-11-26 (arXiv versions); constants are the papers' defaults or, where a paper gives several, the setting
for its feature-level dataset; all are fixed here before any run. Aggregates only leave AutoDL.
  OPM       Wei, Du, Hu, Wen, T-PAMI 2024 (arXiv 2410.11582), on-the-fly prediction modulation: late-fusion backbone (sum of
            unimodal linear heads); s_i^m = true-class probability of modality m's component (Eq. 6); rho_m = mean over
            other modalities of sum_B s^m / sum_B s^j (Eq. 7); next-batch drop probability q_m = q_base (1 + lam tanh(rho_m-1))
            if rho_m > 1 else 0, capped at 1 (Eq. 8); each sample's encoder output of m is zeroed with probability q_m
            during training only. q_base = 0.5, lam = 0.5 (paper, Fig. 7).
  MMPARETO  Wei & Hu, ICML 2024 (arXiv 2405.17730): concatenation head for the multimodal loss plus one linear head per
            modality for the unimodal losses; for each encoder k, g_m = grad of the multimodal loss, g_u = grad of the
            unimodal loss k; if cos(g_m, g_u) >= 0 then h' = g_m + g_u, else h' = 2a g_m + 2(1-a) g_u with the min-norm
            (Pareto) weight a = clip((g_u-g_m).g_u / |g_m-g_u|^2, 0, 1); h = gamma |g_m+g_u| h'/|h'| (Alg. 1, Eq. 16),
            gamma = 1.5. Heads use the summed gradient. (The paper uses SGD; Adam is kept for all comparators here.)
  MLA       Zhang, Latham, Yao, CVPR 2024 (arXiv 2311.10707): shared linear head g over per-modality encoders; each
            mini-batch is used once per modality in turn (t mod M), updating that encoder and g; the gradient of g's
            weight is multiplied by P_t (Eq. 3), P updated by recursive least squares with the batch-mean encoder output
            (Eq. 4-5), P_0 = I, alpha = 1; inference: entropy-weighted sum of unimodal logits (Eqs. 6-8, binary entropy).
  DR        Wei, Li, Hu, ECCV 2024 (arXiv 2407.09705), diagnosing and re-learning: late-fusion backbone trained with BCE
            on 80% of the training participants; after epochs t with t mod H == 0 (H = 5), per modality k: 2-means
            clustering purity of encoder outputs on the training part and on the held-out 20% of participants
            (participant-disjoint validation, Eq. 3), gap g_k = |P_D - P_V| (Eq. 4), alpha_k = tanh(lam g_k) (Eq. 5),
            theta_k <- (1-alpha_k) theta_k + alpha_k theta_k^init (Eq. 6); lam = 8 (paper's CMU-MOSI feature setting).
  G2D       Rakib & Bagavathi, ICCV 2025 (arXiv 2506.21514), gradient-guided distillation: three unimodal teachers
            (same encoder + linear head) trained first on the same rows, epochs and optimiser, then frozen; student =
            encoders + concatenation head with L = BCE + alpha sum_m |phi_s^m - phi_t^m|^2 + beta sum_m KL(teacher_m ||
            student) (Eqs. 1-4; Bernoulli KL, temperature 1, alpha = beta = 1 as in the paper); sequential modality
            prioritisation (Eqs. 5-8): teachers' true-class confidence ranks the modalities; only the weakest encoder is
            updated for tau1 epochs, then only the second weakest for tau2, then all for tau3; (tau1, tau2, tau3) =
            (6, 6, 18) = the paper's (50, 50, 150) scaled to 30 epochs; the fusion head is always updated.
Usage (MDPE): fusion_baselines3.py TABLE SPLIT TEXT LABELS OUT [--methods OPM,MMPARETO,MLA,DR,G2D]"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cerm_p1 as R  # noqa: E402
import cqi_p1 as cq  # noqa: E402
import e10_text_acoustic as e10  # noqa: E402
import e11_at_b1 as e11  # noqa: E402
import fusion_baselines as FB  # noqa: E402

METHODS = ("OPM", "MMPARETO", "MLA", "DR", "G2D")
TAU = (6, 6, 18)
H, WD, EPOCHS, BS = FB.H, FB.WD, FB.EPOCHS, FB.BS
Q_BASE, OPM_LAM, GAMMA, MLA_ALPHA, DR_LAM, DR_H = 0.5, 0.5, 1.5, 1.0, 8.0, 5
bce = nn.functional.binary_cross_entropy_with_logits


class Net(nn.Module):
    def __init__(self, method, dims):
        super().__init__()
        self.m = method
        self.enc = nn.ModuleList([FB.Enc(d) for d in dims])
        if method == "MLA":
            self.g = nn.Linear(H, 1)
        else:
            self.heads = nn.ModuleList([nn.Linear(H, 1) for _ in dims])
        if method in ("MMPARETO", "G2D"):
            self.mm = nn.Linear(H * len(dims), 1)

    def hs(self, xs, mask=None):
        h = [e(x) for e, x in zip(self.enc, xs)]
        return h if mask is None else [a * mk[:, None] for a, mk in zip(h, mask)]

    def uni(self, h):
        if self.m == "MLA":
            return [self.g(a)[:, 0] for a in h]
        return [hd(a)[:, 0] for hd, a in zip(self.heads, h)]

    def forward(self, xs):
        h = self.hs(xs)
        u = self.uni(h)
        if self.m in ("MMPARETO", "G2D"):
            return self.mm(torch.cat(h, 1))[:, 0]
        if self.m == "MLA":  # test-time entropy weighting (Eqs. 6-8)
            U = torch.stack(u, 1)
            p = torch.sigmoid(U).clamp(1e-6, 1 - 1e-6)
            e = -(p * p.log() + (1 - p) * (1 - p).log())
            lam = torch.softmax(e.max(1, keepdim=True).values - e, 1)
            return (lam * U).sum(1)
        return sum(u)


def _batches(n, rng):
    return np.array_split(rng.permutation(n), max(1, n // BS))


def _flat(gs, ps):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, ps)])


def _purity(F, y, seed):
    lab = KMeans(2, n_init=10, random_state=seed).fit_predict(F)
    return float(sum(max(np.sum((lab == c) & (y == k)) for k in (0, 1)) for c in (0, 1)) / len(y))


def train3(method, Xtr, y, lr, seed, dev, groups=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = [torch.tensor(x, dtype=torch.float32, device=dev) for x in Xtr]
    Y = torch.tensor(y, dtype=torch.float32, device=dev)
    net = Net(method, [x.shape[1] for x in Xtr]).to(dev)
    n, M = len(y), len(X)
    if method == "DR":
        assert groups is not None
        fit, val = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(np.zeros(n), y, groups))
        init = [copy.deepcopy(e.state_dict()) for e in net.enc]
    else:
        fit, val = np.arange(n), None
    if method == "G2D":  # unimodal teachers, trained first and frozen
        teach = []
        for m in range(M):
            enc, hd = FB.Enc(X[m].shape[1]).to(dev), nn.Linear(H, 1).to(dev)
            o = torch.optim.Adam(list(enc.parameters()) + list(hd.parameters()), lr=lr, weight_decay=WD)
            enc.train()
            for _ in range(EPOCHS):
                for b in _batches(n, rng):
                    lt = bce(hd(enc(X[m][b]))[:, 0], Y[b])
                    o.zero_grad()
                    lt.backward()
                    o.step()
            enc.eval()
            teach.append((enc, hd))
        with torch.no_grad():
            T_feat = [teach[m][0](X[m]) for m in range(M)]
            T_logit = [teach[m][1](T_feat[m])[:, 0] for m in range(M)]
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=WD)
    q = np.zeros(M)
    P = torch.eye(H, device=dev)
    for ep in range(EPOCHS):
        net.train()
        for b in _batches(len(fit), rng):
            b = fit[b]
            xb, yb = [x[b] for x in X], Y[b]
            if method == "OPM":
                mask = [torch.tensor((rng.random(len(b)) >= q[m]).astype(np.float32), device=dev) for m in range(M)]
                u = net.uni(net.hs(xb, mask))
                loss = bce(sum(u), yb)
                with torch.no_grad():  # discrepancy from unmasked components
                    s = torch.stack([FB.conf(v, yb).sum() for v in net.uni(net.hs(xb))])
                    rho = torch.stack([torch.mean(torch.stack([s[m] / s[j].clamp_min(1e-8) for j in range(M) if j != m])) for m in range(M)])
                q = np.array([min(1.0, Q_BASE * (1 + OPM_LAM * np.tanh(float(r) - 1))) if r > 1 else 0.0 for r in rho])
                opt.zero_grad()
                loss.backward()
                opt.step()
            elif method == "MMPARETO":
                h = net.hs(xb)
                lm = bce(net.mm(torch.cat(h, 1))[:, 0], yb)
                lu = [bce(v, yb) for v in net.uni(h)]
                opt.zero_grad()
                (lm + sum(lu)).backward(retain_graph=True)  # heads: summed gradient
                for k in range(M):
                    ps = list(net.enc[k].parameters())
                    gm = _flat(torch.autograd.grad(lm, ps, retain_graph=True, allow_unused=True), ps)
                    gu = _flat(torch.autograd.grad(lu[k], ps, retain_graph=True, allow_unused=True), ps)
                    if torch.dot(gm, gu) >= 0:
                        hp = gm + gu
                    else:
                        a = torch.clamp(torch.dot(gu - gm, gu) / (gm - gu).pow(2).sum().clamp_min(1e-12), 0, 1)
                        hp = 2 * a * gm + 2 * (1 - a) * gu
                    hk = GAMMA * (gm + gu).norm() * hp / hp.norm().clamp_min(1e-12)
                    o = 0
                    for p in ps:
                        p.grad = hk[o:o + p.numel()].view_as(p).clone()
                        o += p.numel()
                opt.step()
            elif method == "MLA":
                for m in range(M):
                    h = net.enc[m](xb[m])
                    loss = bce(net.g(h)[:, 0], yb)
                    opt.zero_grad()
                    loss.backward()
                    for k in range(M):
                        if k != m:
                            for p in net.enc[k].parameters():
                                p.grad = None
                    if net.g.weight.grad is not None:
                        net.g.weight.grad = net.g.weight.grad @ P.T  # P symmetric; row-vector form of P grad
                    opt.step()
                    with torch.no_grad():
                        hb = h.detach().mean(0, keepdim=True).T  # (H, 1)
                        qv = P @ hb / (MLA_ALPHA + (hb.T @ P @ hb))
                        P = P - qv @ hb.T @ P
            elif method == "G2D":
                h = net.hs(xb)
                ls = net.mm(torch.cat(h, 1))[:, 0]
                lf = sum(((h[m] - T_feat[m][b]) ** 2).sum(1).mean() for m in range(M))
                ps = torch.sigmoid(ls).clamp(1e-6, 1 - 1e-6)
                lk = 0
                for m in range(M):
                    pt = torch.sigmoid(T_logit[m][b]).clamp(1e-6, 1 - 1e-6)
                    lk = lk + (pt * torch.log(pt / ps) + (1 - pt) * torch.log((1 - pt) / (1 - ps))).mean()
                loss = bce(ls, yb) + 1.0 * lf + 1.0 * lk
                opt.zero_grad()
                loss.backward()
                rank = list(np.argsort([FB.conf(T_logit[m][b], yb).mean().item() for m in range(M)]))  # weakest first
                keep = {rank[0]} if ep < TAU[0] else ({rank[1]} if ep < TAU[0] + TAU[1] else set(range(M)))
                for k in range(M):
                    if k not in keep:
                        for p in net.enc[k].parameters():
                            p.grad = None
                opt.step()
            else:  # DR backbone step
                loss = bce(sum(net.uni(net.hs(xb))), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
        if method == "DR" and ep % DR_H == 0:
            net.eval()
            with torch.no_grad():
                for k in range(M):
                    Fd = net.enc[k](X[k][fit]).cpu().numpy()
                    Fv = net.enc[k](X[k][val]).cpu().numpy()
                    gk = abs(_purity(Fd, y[fit], seed) - _purity(Fv, y[val], seed))
                    ak = float(np.tanh(DR_LAM * gk))
                    cur = net.enc[k].state_dict()
                    net.enc[k].load_state_dict({nm: (1 - ak) * cur[nm] + ak * init[k][nm].to(cur[nm].device) for nm in cur})
    return net


@torch.no_grad()
def score3(net, Xte, dev):
    net.eval()
    return net([torch.tensor(x, dtype=torch.float32, device=dev) for x in Xte]).cpu().numpy().astype(float)


def main():
    ap = argparse.ArgumentParser()
    for a in ("table", "split", "text_dir", "labels", "out"):
        ap.add_argument(a)
    ap.add_argument("--methods", default=",".join(METHODS))
    g = ap.parse_args()
    os.makedirs(g.out, exist_ok=True)
    os.chmod(g.out, 0o700)
    torch.set_num_threads(2)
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
        Xa, Xb = FB.blocks(t, a, b)
        Xtr, Xte = FB.blocks(t, tr, te)
        for m in methods:
            t0 = time.time()
            res = {lr: FB.inner_w(t, b, score3(train3(m, Xa, t.y[a], lr, 1, dev, t.pid[a]), Xb, dev)) for lr in FB.LRS}
            lr = max(res, key=res.get)
            for sd in (1, 2, 3):
                S[m][sd][te] = score3(train3(m, Xtr, t.y[tr], lr, sd, dev, t.pid[tr]), Xte, dev)
            meta[m][f] = dict(lr=lr, inner=res, seconds=time.time() - t0)
            print("fold", f, m, meta[m][f], flush=True)
    pairs = e11.Pairs(t.pid, t.y, t.duration)
    Mb = cq.multiplicities(t, np.arange(n), FB.BOOT, FB.BSEED)

    def Wd(s):
        c, k = cq.person_credit(pairs, s)
        return cq.w_draws(c, k, Mb)

    ci = lambda d: dict(point=float(d[0]), ci95=[float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))])  # noqa: E731
    dc2 = Wd(C2)
    out = dict(protocol="29_FUSION_BASELINES addendum 2", C2=ci(dc2), methods={})
    for m in methods:
        assert all(np.isfinite(S[m][sd]).all() for sd in (1, 2, 3))
        d = [Wd(S[m][sd]) for sd in (1, 2, 3)]
        dm = np.mean(d, 0)
        ens = Wd(np.mean([S[m][sd] for sd in (1, 2, 3)], 0))
        out["methods"][m] = dict(W_seedmean=ci(dm), W_per_seed=[float(x[0]) for x in d], W_ensemble=ci(ens),
                                 minus_C2=ci(dm - dc2), lr=[meta[m][f]["lr"] for f in sorted(meta[m])],
                                 seconds=float(sum(v["seconds"] for v in meta[m].values())))
    json.dump(out, open(f"{g.out}/FUSION_BASELINES3.json", "w"), indent=1)
    for m, v in out["methods"].items():
        print(m, round(v["W_seedmean"]["point"], 4), v["W_seedmean"]["ci95"], "minus C2", round(v["minus_C2"]["point"], 4), v["minus_C2"]["ci95"])
    print("C2", out["C2"])


if __name__ == "__main__":
    main()
