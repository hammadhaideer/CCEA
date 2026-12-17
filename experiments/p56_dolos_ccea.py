"""Protocol 56: CCEA on DOLOS (clip level; 538-clip fit cohort; 5 source-group-disjoint folds of protocol 30).
Written and hashed before any outcome of this runner.

DOLOS has no verified speaker identities, so CCEA's within-person group W cannot be formed. CCEA-D is CCEA with the two
groups that need no identity: specialist evidence E and low-rank cross-modal interactions I. Everything else follows P54:
    s(x) = s_C2(x) + Delta(x),  Delta = b + w_E' e + g_I w_I' phi,  fitted by L2 logistic regression with s_C2 as a FIXED
    offset (p54_ccea.fit_offset, float64 L-BFGS), penalty 1/2||w||^2 against C_D * sum logloss.
  C2      linear T+A+V of protocol 30 (dolos_compare.ridge: per-fold standardisation, l2 logistic, C from CS by 3-fold
          source-group CV inside the training folds, AUROC criterion). Reproduces DOLOS_COMPARE3 linear T+A+V (.597).
  spec m  the same estimator on block m alone (T, A, V).
  E       cross-fitted specialist logits (3), standardised on the fitting rows.
  I       top-8 principal components per modality (fitting rows), all products T-A, T-V, A-V (192 columns), times g_I.
Nesting: training offsets are out-of-fold logits (source-group 3-fold inside the outer training clips, C fixed at the outer
choice); inside each inner source-group split (a, b) the offsets on a are inner out-of-fold logits on a and on b are a-fitted.
Residual settings chosen by summed inner log-loss on b; the outer test fold is never used for selection. Shortcut (as
P54, stated): inside inner splits the C of C2 and of each specialist is fixed at the outer-training choice, which used the
inner validation labels, so inner residual losses can be mildly optimistic; coefficients are fully cross-fitted.
Arms: C2; STACK = C2 + Delta(E), CR (6); LR = C2 + Delta(I, g_I = 1), CR (6); CCEA-D = C2 + Delta(E, g_I I), g_I in
(.5, 1) x CR (12); CCEA-D-noE, CCEA-D-noI refits at CCEA-D's settings. CR = 1e-6..1e-1 (P54).
Metric (protocol 30): clip AUROC per held-out fold, equal-weight mean over the 5 folds; 2,000 source-group bootstrap
replicates within fold (seed 20261130); paired differences on the same draws.
PRE-STATED READING (before any outcome): CCEA-D is PROMISING on DOLOS only if CCEA-D - C2 >= +.010 with 95% lower bound
> 0. Otherwise NOT PROMISING. STACK - C2, LR - C2, CCEA-D - STACK and the ablations are descriptive. Exploratory
(speaker keys unverified, overlap across folds possible), as protocol 30.
Outputs: results_P56.json (aggregates only). Usage: p56_dolos_ccea.py DOLOS_ROOT FEAT_NPZ OUT_JSON | --synthetic"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p53_joint import pcs  # noqa: E402
from p54_ccea import CR, FAILS, fit_offset  # noqa: E402
from p54_isr import logloss  # noqa: E402

CS = (1e-4, 3e-4, 1e-3, 1e-2, 1e-1, 1.0)  # = dolos_compare.CS (asserted in main)
GI = (.5, 1.0)
MODS = ("T", "A", "V")
BOOT, BSEED = 2000, 20261130


def std(tr, te):
    mu, sd = tr.mean(0), tr.std(0) + 1e-6
    return (tr - mu) / sd, (te - mu) / sd


def lin(Xa, ya, Xb, c):
    xa, xb = std(Xa, Xb)
    return LogisticRegression(C=c, max_iter=3000).fit(xa, ya).decision_function(xb)


def ridge_c(Xtr, ytr, gtr, Xte):
    """dolos_compare.ridge, also returning the chosen C."""
    best, bc = -1, CS[0]
    for c in CS:
        s = [roc_auc_score(ytr[b], lin(Xtr[a], ytr[a], Xtr[b], c)) for a, b in GroupKFold(3).split(Xtr, ytr, gtr)]
        if np.mean(s) > best:
            best, bc = np.mean(s), c
    return lin(Xtr, ytr, Xte, bc), bc


def crossfit(X, y, g, a, b, c):
    """Out-of-fold logits on a (source-group 3-fold inside a) and a-fitted logits on b, at fixed C."""
    oof = np.full(len(a), np.nan)
    for i, j in GroupKFold(3).split(a, groups=g[a]):
        oof[j] = lin(X[a[i]], y[a[i]], X[a[j]], c)
    return oof, lin(X[a], y[a], X[b], c)


class Resid:
    def __init__(self, X, a, b, off, ev):
        self.oa, self.ob = off
        ea, eb = np.column_stack([ev[m][0] for m in MODS]), np.column_stack([ev[m][1] for m in MODS])
        mu, sd = ea.mean(0), ea.std(0) + 1e-12
        self.E = ((ea - mu) / sd, (eb - mu) / sd)
        P = {m: pcs(*std(X[m][a], X[m][b])) for m in MODS}
        pr = [tuple((P[m][j][:, :, None] * P[n][j][:, None, :]).reshape(len(P[m][j]), -1) for j in (0, 1))
              for i, m in enumerate(MODS) for n in MODS[i + 1:]]
        ia, ib = np.hstack([p[0] for p in pr]), np.hstack([p[1] for p in pr])
        sd = ia.std(0) + 1e-12
        self.I = (ia / sd, ib / sd)

    def X(self, use=("E", "I"), gI=1.0):
        xa = [self.E[0]] * ("E" in use) + [self.I[0] * gI] * ("I" in use)
        xb = [self.E[1]] * ("E" in use) + [self.I[1] * gI] * ("I" in use)
        return np.hstack(xa), np.hstack(xb)


def run(X, y, fold, grp):
    n = len(y)
    XA = np.hstack([X[m] for m in MODS])
    S, INFO = {}, {}
    for f in np.unique(fold):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        z2, c2 = ridge_c(XA[tr], y[tr], grp[tr], XA[te])
        sp = {m: ridge_c(X[m][tr], y[tr], grp[tr], X[m][te]) for m in MODS}
        Cs = {"C2": c2, **{m: sp[m][1] for m in MODS}}
        caches = []
        for i, j in GroupKFold(3).split(tr, groups=grp[tr]):
            a, b = tr[i], tr[j]
            caches.append((a, b, Resid(X, a, b, crossfit(XA, y, grp, a, b, c2),
                                       {m: crossfit(X[m], y, grp, a, b, Cs[m]) for m in MODS})))
        sel, info = {}, {}

        def choose(name, settings):
            L = np.zeros(len(settings))
            for a, b, R in caches:
                for k, (C, kw) in enumerate(settings):
                    xa, xb = R.X(**kw)
                    z = fit_offset(xa, y[a], R.oa, xb, R.ob, C, f"{name} f{f}")
                    L[k] += np.inf if z is None else logloss(y[b], z)
            k = int(np.argmin(L))
            sel[name] = settings[k]
            info[name] = dict(C=settings[k][0], **{q: v for q, v in settings[k][1].items() if q != "use"},
                              min_inner_loss=float(L[k] / len(caches)), n_nonfinite=int((~np.isfinite(L)).sum()))

        choose("STACK", [(C, dict(use=("E",))) for C in CR])
        choose("LR", [(C, dict(use=("I",), gI=1.0)) for C in CR])
        choose("CCEA-D", [(C, dict(use=("E", "I"), gI=g)) for g in GI for C in CR])
        oof = np.full(len(tr), np.nan)
        for i, j in GroupKFold(3).split(tr, groups=grp[tr]):
            oof[j] = lin(XA[tr[i]], y[tr[i]], XA[tr[j]], c2)
        ev = {}
        for m in MODS:
            o = np.full(len(tr), np.nan)
            for i, j in GroupKFold(3).split(tr, groups=grp[tr]):
                o[j] = lin(X[m][tr[i]], y[tr[i]], X[m][tr[j]], Cs[m])
            ev[m] = (o, sp[m][0])
        R = Resid(X, tr, te, (oof, z2), ev)
        out = {"C2": z2, **{f"spec_{m}": sp[m][0] for m in MODS}}
        for name in ("STACK", "LR", "CCEA-D"):
            C, kw = sel[name]
            xa, xb = R.X(**kw)
            out[name] = fit_offset(xa, y[tr], R.oa, xb, R.ob, C, f"{name} refit f{f}")
        C, kw = sel["CCEA-D"]
        for g in ("E", "I"):
            k2 = {**kw, "use": tuple(u for u in kw["use"] if u != g)}
            xa, xb = R.X(**k2)
            out[f"CCEA-D-no{g}"] = fit_offset(xa, y[tr], R.oa, xb, R.ob, C, f"no{g} refit f{f}")
        for k, v in out.items():
            assert v is not None, (k, "outer refit failed to converge")
            S.setdefault(k, np.full(n, np.nan))[te] = v
        INFO[int(f)] = dict(C_outer=Cs, **info)
        print("fold", f, json.dumps(INFO[int(f)], default=float), flush=True)
    return S, INFO


def evaluate(S, y, fold, grp, base="C2"):
    rng = np.random.default_rng(BSEED)
    folds = np.unique(fold)
    idx = {f: np.flatnonzero(fold == f) for f in folds}
    gidx = {f: {g: idx[f][grp[idx[f]] == g] for g in np.unique(grp[idx[f]])} for f in folds}
    assert all(len(np.unique(y[idx[f]])) == 2 for f in folds), "a held-out fold has one class"
    assert all(len(np.unique(fold[grp == q])) == 1 for q in np.unique(grp)), "a source group spans outer folds"

    def per_fold(s, sel=None):
        return np.array([roc_auc_score(y[ii], s[ii]) if len(np.unique(y[ii])) == 2 else np.nan
                         for ii in ((idx[f] if sel is None else sel[f]) for f in folds)])
    draws = []
    for _ in range(BOOT):
        draws.append({f: np.concatenate([gidx[f][g] for g in np.array(list(gidx[f]))[rng.choice(len(gidx[f]), len(gidx[f]))]])
                      for f in folds})
    ci = lambda v: [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]  # noqa: E731
    D = {k: np.array([np.nanmean(per_fold(s, d)) for d in draws]) for k, s in S.items()}
    one = int(sum(any(len(np.unique(y[d[f]])) < 2 for f in folds) for d in draws))
    res = {k: dict(auroc_per_fold=[float(v) for v in per_fold(s)], auroc_mean=float(np.nanmean(per_fold(s))), ci95=ci(D[k]))
           for k, s in S.items()}
    pairs = {f"{a} - {b}": dict(point=res[a]["auroc_mean"] - res[b]["auroc_mean"], ci95=ci(D[a] - D[b]))
             for a, b in [("CCEA-D", base), ("STACK", base), ("LR", base), ("CCEA-D", "STACK"), ("CCEA-D", "LR"),
                          ("CCEA-D", "CCEA-D-noE"), ("CCEA-D", "CCEA-D-noI")]}
    p = pairs[f"CCEA-D - {base}"]
    res["_draws_with_single_class_fold"] = one
    return res, pairs, "PROMISING" if p["point"] >= .010 and p["ci95"][0] > 0 else "NOT PROMISING"


def load_fit(root):
    """Amendment 1 (before any outcome): the fields of datasets_api.load_dolos_fit that this protocol uses (clip id, label,
    fold, source group), read from the same two files in the same order; the per-clip JSONs it also opens (duration,
    acoustic) are not used here. Equality with load_dolos_fit is checked on the host that has both (p56_loader_check)."""
    import csv
    from pathlib import Path
    from types import SimpleNamespace
    root = Path(root)
    man = list(csv.DictReader(open(root / "cohort_manifest_v1.csv", encoding="utf-8")))
    lab = {r["pid"]: r for r in csv.DictReader(open(root / "dolos_fit_labels_cues.csv", encoding="utf-8"))}
    assert all(r["pid"] in lab for r in man), "fit-cohort clip without label row"
    return SimpleNamespace(unit=np.array([r["pid"] for r in man]), group=np.array([r["source_group"] for r in man]),
                           fold=np.array([int(r["fold"]) for r in man]), y=np.array([int(float(lab[r["pid"]]["y"])) for r in man]))


def synthetic():
    """Outcome-free check: label carried by a T x A product; CCEA-D (with I) must beat C2 and CCEA-D-noI."""
    rng = np.random.default_rng(0)
    n, G = 600, 60
    grp = rng.integers(0, G, n)
    fold = grp % 5
    X = {m: rng.normal(size=(n, 12)) for m in MODS}
    X["T"][:, 0] *= 3
    X["A"][:, 0] *= 3
    y = (X["T"][:, 0] * X["A"][:, 0] + rng.normal(scale=2.0, size=n) > 0).astype(int)
    S, _ = run(X, y, fold, grp)
    res, pairs, v = evaluate(S, y, fold, grp)
    a = {k: round(r["auroc_mean"], 3) for k, r in res.items() if not k.startswith("_")}
    print(a, v)
    assert a["CCEA-D"] > a["C2"] + .05 and a["CCEA-D"] > a["CCEA-D-noI"] + .05, a
    print("P56_SYNTHETIC_OK")


def main():
    if sys.argv[1:] == ["--synthetic"]:
        return synthetic()
    import hashlib
    import dolos_compare as DC
    assert tuple(DC.CS) == CS
    root, feat, out = sys.argv[1:4]
    assert not os.path.exists(out), "refusing to overwrite an existing result"
    t = load_fit(root)
    z = np.load(feat)
    pos = {p: i for i, p in enumerate(z["pid"])}
    r = np.array([pos[u] for u in t.unit])
    X = {k: z[k][r].astype(np.float64) for k in MODS}
    y, fold, grp = t.y, t.fold, t.group
    S, INFO = run(X, y, fold, grp)
    XA = np.hstack([X[m] for m in MODS])
    chk = np.full(len(y), np.nan)  # reproduce dolos_compare's linear T+A+V exactly
    for f in np.unique(fold):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        chk[te] = DC.ridge(XA[tr], y[tr], grp[tr], XA[te])
    res, pairs, v = evaluate(S, y, fold, grp)
    here = os.path.dirname(os.path.abspath(__file__))
    h = lambda q: hashlib.sha256(open(q, "rb").read()).hexdigest()  # noqa: E731
    json.dump(dict(protocol="56_DOLOS_CCEA_D", n=int(len(y)), groups=int(len(np.unique(grp))),
                   folds=[int((fold == f).sum()) for f in np.unique(fold)], verdict=v, models=res, pairs=pairs,
                   C2_equals_protocol30_linear=float(np.abs(chk - S["C2"]).max()), fold_info=INFO,
                   convergence_failures=FAILS, code={q: h(os.path.join(here, q)) for q in
                                                     ("p56_dolos_ccea.py", "p54_ccea.py", "p54_isr.py", "p53_joint.py",
                                                      "dolos_compare.py", "datasets_api.py")},
                   features_sha256=h(feat), note="exploratory; source-group-disjoint; speaker keys unverified; W group "
                   "not formed (no verified identities)"), open(out, "w"), indent=1, default=float)
    print("VERDICT", v)
    for k, x in ((k, x) for k, x in res.items() if not k.startswith("_")):
        print(k, round(x["auroc_mean"], 4), [round(q, 4) for q in x["ci95"]])
    for k, x in pairs.items():
        print(k, round(x["point"], 4), [round(q, 4) for q in x["ci95"]])


if __name__ == "__main__":
    main()
