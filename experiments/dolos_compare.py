"""Protocol 30 (2026-11-26, roster decision): DOLOS fit cohort (538 clips, 5 source-group-disjoint folds),
exploratory pooled comparison. Speaker keys are unverified; speaker overlap across folds is possible; PCAO itself is not
trainable here (no within-person pairs). Inputs from dolos_features.py: T (CLIP text of Whisper transcript), A (WavLM-Base+
equal-layer mean+SD), V (CLIP ViT-B/16 face crops mean+SD). Linear models: l2-logistic, C from the MDPE grid chosen by
3-fold source-group CV inside the training folds, standardisation fitted on training clips. Neural comparators: the
protocol-29 implementations (fusion_baselines.py / fusion_baselines2.py) unchanged, LR from {1e-3, 3e-4} on one inner
source-group split by AUROC. Metric: clip-level AUROC per held-out fold; equal-weight mean of the 5 folds; 2,000
source-group bootstrap replicates within fold (seed 20261130) for intervals and paired differences to linear T+A+V.
Aggregates only. Usage: dolos_compare.py DOLOS_ROOT FEAT_NPZ OUT_JSON"""
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets_api as DA  # noqa: E402
import fusion_baselines as FB  # noqa: E402
import fusion_baselines2 as FB2  # noqa: E402

CS = (1e-4, 3e-4, 1e-3, 1e-2, 1e-1, 1.0)
LIN = {"T": ("T",), "A": ("A",), "V": ("V",), "T+A": ("T", "A"), "T+V": ("T", "V"), "A+V": ("A", "V"), "T+A+V": ("T", "A", "V")}
NEURAL = ("TFN", "LMF", "OGMGE", "PMR", "AGM", "RECON", "MISA", "GBLEND")


def std(tr, te):
    mu, sd = tr.mean(0), tr.std(0) + 1e-6
    return (tr - mu) / sd, (te - mu) / sd


def ridge(Xtr, ytr, gtr, Xte):
    best, bc = -1, CS[0]
    for c in CS:
        s = []
        for a, b in GroupKFold(3).split(Xtr, ytr, gtr):
            xa, xb = std(Xtr[a], Xtr[b])
            s.append(roc_auc_score(ytr[b], LogisticRegression(C=c, max_iter=3000).fit(xa, ytr[a]).decision_function(xb)))
        if np.mean(s) > best:
            best, bc = np.mean(s), c
    xa, xb = std(Xtr, Xte)
    return LogisticRegression(C=bc, max_iter=3000).fit(xa, ytr).decision_function(xb)


def neural(m, Xr_tr, ytr, gtr, Xr_te, lr, seed, dev):
    """Raw (unstandardised) blocks in; every standardisation is fitted on the rows that are trained on (rev. 1)."""
    T_ = lambda a: [torch.tensor(x, dtype=torch.float32, device=dev) for x in a]  # noqa: E731
    Xtr, Xte = zip(*[std(a, b) for a, b in zip(Xr_tr, Xr_te)])
    if m == "MISA":
        fn = FB2.train_misa(T_(Xtr), torch.tensor(ytr, dtype=torch.float32, device=dev), lr, seed, dev)
        with torch.no_grad():
            return fn(T_(Xte)).cpu().numpy().astype(float)
    if m == "GBLEND":
        fi, va = next(GroupKFold(4).split(ytr, ytr, gtr))  # weight estimation on a held-out quarter of source groups
        Xf, Xv = zip(*[std(x[fi], x[va]) for x in Xr_tr])
        _, w = FB2.gb_run(T_(Xf), torch.tensor(ytr[fi], dtype=torch.float32, device=dev), T_(Xv),
                          torch.tensor(ytr[va], dtype=torch.float32, device=dev), lr, seed, dev)
        mm, _ = FB2.gb_run(T_(Xtr), torch.tensor(ytr, dtype=torch.float32, device=dev), None, None, lr, seed, dev, w)
        mm.eval()
        with torch.no_grad():
            return mm(T_(Xte))[3].cpu().numpy().astype(float)
    return FB.score(FB.train(m, list(Xtr), ytr, lr, seed, dev), list(Xte), dev)


def main():
    root, feat, out = sys.argv[1:4]
    t = DA.load_dolos_fit(root)
    z = np.load(feat)
    pos = {p: i for i, p in enumerate(z["pid"])}
    r = np.array([pos[u] for u in t.unit])
    X = {k: z[k][r].astype(np.float64) for k in ("T", "A", "V")}
    y, fold, grp = t.y, t.fold, t.group
    n = len(y)
    dev = "cuda"
    S = {m: np.full(n, np.nan) for m in list(LIN) + list(NEURAL)}
    lrs = {m: [] for m in NEURAL}
    for f in np.unique(fold):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        for m, bl in LIN.items():
            S[m][te] = ridge(np.hstack([X[b][tr] for b in bl]), y[tr], grp[tr], np.hstack([X[b][te] for b in bl]))
        a, b = next(GroupKFold(3).split(tr, y[tr], grp[tr]))
        a, b = tr[a], tr[b]
        R_ = lambda r: [X[k][r] for k in ("T", "A", "V")]  # noqa: E731
        for m in NEURAL:
            res = {lr: roc_auc_score(y[b], neural(m, R_(a), y[a], grp[a], R_(b), lr, 1, dev)) for lr in FB.LRS}
            lr = max(res, key=res.get)
            lrs[m].append(lr)
            S[m][te] = np.mean([neural(m, R_(tr), y[tr], grp[tr], R_(te), lr, sd, dev) for sd in (1, 2, 3)], 0)
        print("fold", f, flush=True)
    rng = np.random.default_rng(20261130)
    folds = np.unique(fold)
    idx = {f: np.flatnonzero(fold == f) for f in folds}
    gidx = {f: {g: idx[f][grp[idx[f]] == g] for g in np.unique(grp[idx[f]])} for f in folds}

    def per_fold(s, sel=None):
        out_ = []
        for f in folds:
            ii = idx[f] if sel is None else sel[f]
            out_.append(roc_auc_score(y[ii], s[ii]) if len(np.unique(y[ii])) == 2 else np.nan)
        return np.array(out_)

    assert all(len(np.unique(y[idx[f]])) == 2 for f in folds), "a held-out fold has one class"
    draws = []
    for _ in range(2000):
        sel = {}
        for f in folds:
            gs = list(gidx[f])
            pick = rng.choice(len(gs), len(gs), replace=True)
            sel[f] = np.concatenate([gidx[f][gs[k]] for k in pick])
        draws.append(sel)
    ci = lambda v: [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]  # noqa: E731
    base = "T+A+V"
    bd = np.array([np.nanmean(per_fold(S[base], d)) for d in draws])
    one_class = int(sum(any(len(np.unique(y[d[f]])) < 2 for f in folds) for d in draws))
    res = dict(protocol="30_DOLOS_COMPARE rev1", n=n, draws_with_single_class_fold=one_class,
               estimand="clip AUROC of the 3-seed logit ensemble for neural methods (MDPE reports the seed mean of W)", folds=[int(len(idx[f])) for f in folds], groups=int(len(np.unique(grp))),
               note="exploratory; source-group-disjoint; speaker keys unverified; PCAO not trainable (no within-person pairs)",
               models={})
    for m in S:
        pf = per_fold(S[m])
        md = np.array([np.nanmean(per_fold(S[m], d)) for d in draws])
        res["models"][m] = dict(auroc_per_fold=[float(v) for v in pf], auroc_mean=float(np.nanmean(pf)), ci95=ci(md),
                                minus_TAV=float(np.nanmean(pf) - np.nanmean(per_fold(S[base]))), minus_TAV_ci95=ci(md - bd),
                                **({"lr": lrs[m]} if m in lrs else {}))
        print(m, round(res["models"][m]["auroc_mean"], 4), [round(v, 4) for v in res["models"][m]["ci95"]],
              "dTAV", round(res["models"][m]["minus_TAV"], 4), [round(v, 4) for v in res["models"][m]["minus_TAV_ci95"]], flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
