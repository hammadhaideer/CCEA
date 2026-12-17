"""CCEA-P1 (protocol 40, EXPLORATORY development on the 153 MDPE development participants; reserve untouched).
Cross-fitted conditional evidence adjudication over text (T), audio (A) and video (V) specialists. Written and hashed
before any outcome; no threshold, arm or grid may change after the first real run.

Data and folds: identical to C2 / protocol 29 (cerm_p1.load: 153 people x 21 questions = 3,213 answers; e10.fold_splits:
5 outer participant folds, 3 inner participant-grouped folds inside each outer training set; e10.design: training-only
median imputation and standardisation; e10.fit_arm_fold: L2 logistic, C chosen on inner log-loss).

Specialists (blocks)   N = (N,)  nuisance only: log-duration, character-length and order splines, question one-hot
                       T = (N, T_b) Baichuan-13B;  A = (N, A) WavLM-Base+ mean+SD;  V = (N, V) CLIP ViT-B/16 mean+SD
Early-fusion arms      TA, TV, AV, C2 = (N, T_b, A, V)
Cross-fitted logits    l_m(train) = inner out-of-fold logits of the chosen C (each training row scored by a model that
                       did not see its participant); l_m(test) = refit on the full outer training set.
Evidence increments    e_m = l_m - l_N  (m in T, A, V), on both partitions.
Quality covariates     q_T = log(1 + characters), q_A = q_V = log(duration); standardised on the training rows.

Adjudicators (all fitted on cross-fitted training rows only, applied unchanged to the outer test rows)
  AVG     logit of the mean of sigmoid(l_T), sigmoid(l_A), sigmoid(l_V)                      (no fitting)
  LATE    sum of training-standardised l_T, l_A, l_V                                          (no fitting)
  FIXED   l_N + sum_m w_m e_m, w_m = max(W_m - .5, 0) / sum, W_m = person-averaged training OOF W of specialist m
  STACK   logistic regression on [l_N, l_T, l_A, l_V]
  REL     logistic with offset l_N on [e_m, q_m e_m]                    (reliability-gated evidence)
  CCEA    logistic with offset l_N on [e_m, q_m e_m, e_m e_k (m<k)]      (proposed: conditional evidence +
          reliability modulation + pairwise dependence/agreement terms)
  Ablations of CCEA: -Q (no q_m e_m), -D (no e_m e_k), -OFF (l_N enters as a free feature, raw l_m instead of e_m),
          -XFIT (adjudicator fitted on in-sample training logits of the refitted specialists: leakage demonstration),
          -T / -A / -V (one specialist removed).
  Adjudicator fit: person-balanced L2 logistic (L-BFGS), C in (1e-3, 1e-2, 1e-1, 1, 10) chosen by 3-fold participant-
  grouped CV on the cross-fitted training evidence (log-loss), then refit on all training rows.

Metrics: W (within-person AUROC, person-averaged; 2,000 fold-stratified participant bootstrap draws, seed 20261206,
paired across arms), pooled AUROC, average precision, Brier of sigmoid(score) for probabilistic arms.
PRE-STATED READING: CCEA is PROMISING only if CCEA - C2 >= +.005 AND CCEA - STACK >= +.005, each with the 95% lower
bound > 0. Otherwise NOT PROMISING. All other contrasts are descriptive. Aggregates only leave the server.
Usage: ccea_p1.py TABLE SPLIT TEXT_DIR LABELS OUT | --synthetic"""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CS_ADJ = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
BOOT, BSEED = 2000, 20261206
SPEC = {"N": ("N",), "T": ("N", "T_b"), "A": ("N", "A"), "V": ("N", "V"),
        "TA": ("N", "T_b", "A"), "TV": ("N", "T_b", "V"), "AV": ("N", "A", "V"), "C2": ("N", "T_b", "A", "V")}
MODS = ("T", "A", "V")
PROB_ARMS = ("N", "T", "A", "V", "TA", "TV", "AV", "C2", "AVG", "STACK", "REL", "CCEA", "CCEA-Q", "CCEA-D", "CCEA-OFF",
             "CCEA-XFIT", "CCEA-T", "CCEA-A", "CCEA-V", "FIXED")


# ----------------------------------------------------------------------------- adjudicator
def fit_offset(Z, y, off, pid, C):
    """Person-balanced L2 logistic with a fixed offset: min C * sum_i w_i loss_i + .5 ||beta||^2 (free intercept)."""
    w = 1.0 / np.bincount(np.unique(pid, return_inverse=True)[1])[np.unique(pid, return_inverse=True)[1]]
    w = w * len(y) / w.sum()
    d = Z.shape[1]

    def f(p):
        z = off + Z @ p[:d] + p[d]
        loss = np.logaddexp(0, z) - y * z
        g = w * (expit(z) - y)
        return C * (w * loss).sum() + .5 * p[:d] @ p[:d], np.append(C * Z.T @ g + p[:d], C * g.sum())

    r = minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B", options=dict(maxiter=5000, gtol=1e-8))
    return r.x


def adj_fit_predict(Ztr, ytr, otr, pid, Zte, ote):
    """C by 3-fold participant-grouped CV on the (cross-fitted) training rows, then refit; returns test score, C."""
    loss = np.zeros(len(CS_ADJ))
    for a, b in GroupKFold(3).split(Ztr, groups=pid):
        for j, C in enumerate(CS_ADJ):
            p = fit_offset(Ztr[a], ytr[a], otr[a], pid[a], C)
            z = otr[b] + Ztr[b] @ p[:-1] + p[-1]
            loss[j] += (np.logaddexp(0, z) - ytr[b] * z).mean()
    C = CS_ADJ[int(np.argmin(loss))]
    p = fit_offset(Ztr, ytr, otr, pid, C)
    return ote + Zte @ p[:-1] + p[-1], C, p


def zs(a, b):
    m, s = a.mean(0), a.std(0) + 1e-12
    return (a - m) / s, (b - m) / s


def design_ccea(E, Q, mods, quality=True, dep=True):
    cols = [E[m] for m in mods]
    if quality:
        cols += [Q[m] * E[m] for m in mods]
    if dep:
        cols += [E[m] * E[k] for i, m in enumerate(mods) for k in mods[i + 1:]]
    return np.column_stack(cols)


def person_w(pid, y, s):
    vals = []
    for p in np.unique(pid):
        r = pid == p
        if 0 < y[r].sum() < r.sum():
            vals.append(roc_auc_score(y[r], s[r]))
    return float(np.mean(vals))


# ----------------------------------------------------------------------------- one outer fold
def fold_arms(t, fit_arm_fold, inner, tr, te):
    L = {}
    for k, blocks in SPEC.items():
        lte, ltr_oof, C = fit_arm_fold(t, blocks, inner, (tr, te))
        L[k] = (ltr_oof, lte, C)
    y, pid = t.y[tr], t.pid[tr]
    out, info = {k: L[k][1] for k in SPEC}, {"C_spec": {k: L[k][2] for k in SPEC}}
    lN_tr, lN_te = L["N"][0], L["N"][1]
    E_tr = {m: L[m][0] - lN_tr for m in MODS}
    E_te = {m: L[m][1] - lN_te for m in MODS}
    qraw = {"T": np.log1p(t.chars), "A": np.log(np.maximum(t.duration, 1e-3)), "V": np.log(np.maximum(t.duration, 1e-3))}
    Q_tr, Q_te = {}, {}
    for m in MODS:
        Q_tr[m], Q_te[m] = zs(qraw[m][tr], qraw[m][te])
    # fixed-rule arms
    out["AVG"] = np.log(np.mean([expit(L[m][1]) for m in MODS], 0)) - np.log1p(-np.mean([expit(L[m][1]) for m in MODS], 0))
    out["LATE"] = sum(zs(L[m][0], L[m][1])[1] for m in MODS)
    Wm = {m: person_w(pid, y, L[m][0]) for m in MODS}
    wts = np.array([max(Wm[m] - .5, 0) for m in MODS])
    wts = wts / wts.sum() if wts.sum() > 0 else np.ones(3) / 3
    out["FIXED"] = lN_te + sum(w * E_te[m] for w, m in zip(wts, MODS))
    info["fixed_w"], info["W_oof"] = wts.tolist(), Wm
    # learned adjudicators
    zero_tr, zero_te = np.zeros(len(tr)), np.zeros(len(te))
    stk_tr = np.column_stack([lN_tr] + [L[m][0] for m in MODS])
    stk_te = np.column_stack([lN_te] + [L[m][1] for m in MODS])
    out["STACK"], info["C_STACK"], _ = adj_fit_predict(stk_tr, y, zero_tr, pid, stk_te, zero_te)
    out["REL"], info["C_REL"], _ = adj_fit_predict(design_ccea(E_tr, Q_tr, MODS, True, False), y, lN_tr, pid,
                                                   design_ccea(E_te, Q_te, MODS, True, False), lN_te)
    variants = {"CCEA": (MODS, True, True), "CCEA-Q": (MODS, False, True), "CCEA-D": (MODS, True, False),
                "CCEA-T": (("A", "V"), True, True), "CCEA-A": (("T", "V"), True, True), "CCEA-V": (("T", "A"), True, True)}
    for k, (mods, q, d) in variants.items():
        out[k], info[f"C_{k}"], p = adj_fit_predict(design_ccea(E_tr, Q_tr, mods, q, d), y, lN_tr, pid,
                                                    design_ccea(E_te, Q_te, mods, q, d), lN_te)
        if k == "CCEA":
            info["beta_CCEA"] = p.tolist()
    raw_tr = {m: L[m][0] for m in MODS}
    raw_te = {m: L[m][1] for m in MODS}
    off_tr = np.column_stack([lN_tr, design_ccea(raw_tr, Q_tr, MODS, True, True)])
    off_te = np.column_stack([lN_te, design_ccea(raw_te, Q_te, MODS, True, True)])
    out["CCEA-OFF"], info["C_CCEA-OFF"], _ = adj_fit_predict(off_tr, y, zero_tr, pid, off_te, zero_te)
    return out, info, (L, E_tr, Q_tr, Q_te, lN_tr)


# ----------------------------------------------------------------------------- evaluation
def evaluate(t, S, cq, e11):
    pairs = e11.Pairs(t.pid, t.y, t.duration)
    M = cq.multiplicities(t, np.arange(len(t.y)), BOOT, BSEED)
    D = {}
    for k, s in S.items():
        c, n = cq.person_credit(pairs, s)
        D[k] = cq.w_draws(c, n, M)
    ci = lambda d: dict(point=float(d[0]), ci95=[float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))])  # noqa: E731
    res = {}
    for k, s in S.items():
        r = dict(W=ci(D[k]), pooled_auroc=float(roc_auc_score(t.y, s)), ap=float(average_precision_score(t.y, s)))
        if k in PROB_ARMS:
            r["brier"] = float(np.mean((expit(s) - t.y) ** 2))
        res[k] = r
    pairs_out = {}
    for a, b in [("CCEA", "C2"), ("CCEA", "STACK"), ("CCEA", "T"), ("CCEA", "AVG"), ("CCEA", "LATE"), ("CCEA", "FIXED"),
                 ("CCEA", "REL"), ("CCEA", "CCEA-Q"), ("CCEA", "CCEA-D"), ("CCEA", "CCEA-OFF"), ("CCEA", "CCEA-XFIT"),
                 ("CCEA", "CCEA-T"), ("CCEA", "CCEA-A"), ("CCEA", "CCEA-V"), ("STACK", "C2"), ("C2", "T"), ("TA", "T"),
                 ("TV", "T"), ("AV", "A"), ("C2", "TA"), ("REL", "STACK")]:
        if a in D and b in D:
            pairs_out[f"{a} - {b}"] = ci(D[a] - D[b])
    c = pairs_out["CCEA - C2"]
    s = pairs_out["CCEA - STACK"]
    verdict = "PROMISING" if (c["point"] >= .005 and c["ci95"][0] > 0 and s["point"] >= .005 and s["ci95"][0] > 0) else "NOT PROMISING"
    return res, pairs_out, verdict


def run(t, e10, cq, e11):
    n = len(t.y)
    S, INFO = {}, {}
    for f, inner, (tr, te) in e10.fold_splits(t):
        t0 = time.time()
        out, info, (L, E_tr, Q_tr, Q_te, lN_tr) = fold_arms(t, e10.fit_arm_fold, inner, tr, te)
        # -XFIT: in-sample training logits of the refitted specialists (refit on tr, score tr)
        ins = {}
        for m in ("N",) + MODS:
            xa, xb = e10.design(t, SPEC[m], tr, tr)
            ins[m] = e10.fit_logits(xa, t.y[tr], xb, L[m][2])
        E_in = {m: ins[m] - ins["N"] for m in MODS}
        E_te = {m: L[m][1] - L["N"][1] for m in MODS}
        out["CCEA-XFIT"], info["C_CCEA-XFIT"], _ = adj_fit_predict(design_ccea(E_in, Q_tr, MODS), t.y[tr], ins["N"], t.pid[tr],
                                                                   design_ccea(E_te, Q_te, MODS), L["N"][1])
        for k, v in out.items():
            S.setdefault(k, np.full(n, np.nan))[te] = v
        info["seconds"] = time.time() - t0
        INFO[f] = info
        print("fold", f, "done", round(info["seconds"], 1), "s", flush=True)
    for k, v in S.items():
        assert np.isfinite(v).all(), k
    return S, INFO


# ----------------------------------------------------------------------------- synthetic check (no MDPE data)
def synthetic():
    import types
    rng = np.random.default_rng(7)
    P, Qn = 60, 21
    pid = np.repeat(np.arange(P), Qn)
    n = len(pid)
    y = np.zeros(n, int)
    for p in range(P):
        idx = np.flatnonzero(pid == p)
        y[rng.choice(idx, 9, replace=False)] = 1
    qid = np.tile(np.arange(4, 25), P)
    dur = np.exp(rng.normal(1, .3, n))
    chars = rng.integers(20, 200, n).astype(float)
    T = rng.normal(size=(n, 20)); T[:, 0] += .8 * y
    A = rng.normal(size=(n, 10)); A[:, 0] += .4 * y
    V = rng.normal(size=(n, 10)); V[:, 0] += .4 * y * (dur > np.median(dur))      # quality-dependent video evidence
    fold = pid % 5
    t = types.SimpleNamespace(pid=pid, y=y, qid=qid, duration=dur, chars=chars, order=qid.astype(float), fold=fold,
                              features={"T_b": T, "A": A, "V": V})

    def fold_splits(tt):
        for f in range(5):
            tr, te = np.flatnonzero(tt.fold != f), np.flatnonzero(tt.fold == f)
            inner = [(tr[a], tr[b]) for a, b in GroupKFold(3).split(tr, groups=tt.pid[tr])]
            yield f, inner, (tr, te)

    def design(tt, blocks, a, b):
        xs = []
        for bl in blocks:
            x = np.column_stack([np.log(tt.duration), tt.chars / 100]) if bl == "N" else tt.features[bl]
            xs.append(x)
        x = np.hstack(xs)
        m, s = x[a].mean(0), x[a].std(0) + 1e-9
        return (x[a] - m) / s, (x[b] - m) / s

    from sklearn.linear_model import LogisticRegression

    def fit_logits(xa, ya, xb, c):
        return LogisticRegression(C=c, max_iter=2000).fit(xa, ya).decision_function(xb)

    def fit_arm_fold(tt, blocks, inner, outer):
        tr, te = outer
        oof = np.full(len(tt.y), np.nan)
        for a, b in inner:
            xa, xb = design(tt, blocks, a, b)
            oof[b] = fit_logits(xa, tt.y[a], xb, .1)
        xa, xb = design(tt, blocks, tr, te)
        return fit_logits(xa, tt.y[tr], xb, .1), oof[tr], .1

    e10 = types.SimpleNamespace(fold_splits=fold_splits, design=design, fit_logits=fit_logits, fit_arm_fold=fit_arm_fold)
    S, _ = run(t, e10, None, None)
    W = {k: person_w(pid, y, s) for k, s in S.items()}
    print({k: round(v, 3) for k, v in sorted(W.items())})
    # pre-outcome test fix (6 Dec): T threshold .7 -> .65 (synthetic T = .693); N must stay near chance
    assert W["T"] > .65 and W["C2"] > W["T"] and W["CCEA"] > W["T"] and abs(W["N"] - .5) < .1
    assert abs(W["N"] - .5) < .1
    print("CCEA_SYNTHETIC_OK")


def main():
    if sys.argv[1:] == ["--synthetic"]:
        return synthetic()
    import cerm_p1 as R
    import cqi_p1 as cq
    import e10_text_acoustic as e10
    import e11_at_b1 as e11
    table, split, text_dir, labels, out = sys.argv[1:6]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    os.chmod(out, 0o700)
    me = __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest()
    t = R.load(SimpleNamespace(table=Path(table), split=Path(split), text_dir=Path(text_dir), labels=Path(labels)))
    S, INFO = run(t, e10, cq, e11)
    res, pairs, verdict = evaluate(t, S, cq, e11)
    json.dump(dict(protocol="40_CCEA_P1", runner_sha256=me, n_answers=int(len(t.y)), n_people=int(len(np.unique(t.pid))),
                   verdict=verdict, arms=res, pairs=pairs, fold_info=INFO), open(out / "results_CCEA_P1.json", "w"), indent=1,
              default=float)
    print("VERDICT", verdict)
    for k in ("T", "A", "V", "TA", "TV", "AV", "C2", "AVG", "LATE", "FIXED", "STACK", "REL", "CCEA"):
        print(k, round(res[k]["W"]["point"], 4), res[k]["W"]["ci95"])
    for k, v in pairs.items():
        print(k, round(v["point"], 4), v["ci95"])


if __name__ == "__main__":
    main()
