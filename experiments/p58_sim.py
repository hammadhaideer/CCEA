"""Protocol 58: simulation study (synthetic data only; no participant data). Answers Professor Hu's question
"is the residual redundant, and when could it help?" with controlled evidence.

Generator (per condition and seed). P people x Q=21 answers. Blocks N (3 noise dims), T_b (30 dims, within-person
text signal 0.5 on dim 0), A (20 dims), V (20 dims, noise). The A block has an identity component along a unit direction u
with between-person scale s_id and a within-person label effect a_w along the same direction u.
Prevalence regime:
  equal    every person has 9/21 deceptive answers (as MDPE)
  unequal  person prevalence ~ U(.15, .85), independent of A
  simpson  person prevalence ~ U(.15, .85) and the person mean of A along u is -6 * prevalence (between-person direction
           opposes the within-person effect)
Factors: s_id in {0, 6}; a_w in {0, 0.9}; regime in {equal, unequal, simpson}; P = 100; 3 seeds -> 36 datasets.
Arms: C2, C2-PAIR, CCEA, CCEA-PAIR, exactly the P57 runner (p57_pair.run) on the P54 synthetic fold harness
(5 participant folds, 3 inner GroupKFold splits, logistic C grid 1e-4..1).
Metric: mean within-person AUROC over people (p54_isr.person_w), averaged over seeds; seed-level values kept.

PRE-STATED EXPECTATIONS (written before running):
  E1 With a_w = 0.9 and s_id = 6 (within-person audio evidence on a strongly identity-laden direction), CCEA > C2.
  E2 With a_w = 0 (no non-text within-person evidence), CCEA is level with C2 (|diff| < .01): the residual has nothing to add.
  E3 Under 'equal', C2-PAIR is level with C2 (|diff| < .02).
  E4 Under 'simpson', the pairwise arms beat their pooled counterparts.
Results are reported as simulation, never as evidence about real data.
Usage: p58_sim.py OUT_JSON"""
import json
import sys
import time
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import p57_pair as Q7
from p54_ccea import logloss
from p54_isr import person_w

CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def make(seed, P, s_id, a_w, regime, Q=21):
    rng = np.random.default_rng(seed)
    n = P * Q
    pid = np.repeat(np.arange(P), Q)
    prev = np.full(P, 9 / 21) if regime == "equal" else rng.uniform(.15, .85, P)
    y = np.concatenate([rng.permutation((np.arange(Q) < round(q * Q)).astype(int)) for q in prev])
    X = {"N": rng.normal(size=(n, 3)), "T_b": rng.normal(size=(n, 30)), "A": rng.normal(size=(n, 20)),
         "V": rng.normal(size=(n, 20))}
    X["T_b"][:, 0] += .5 * y
    u = rng.normal(size=20)
    u /= np.linalg.norm(u)
    ident = rng.normal(scale=s_id, size=P) if s_id else np.zeros(P)
    if regime == "simpson":
        ident = ident - 6.0 * prev
    X["A"] += np.outer(np.repeat(ident, Q) + a_w * y, u)
    return SimpleNamespace(y=y, pid=pid, fold=pid % 5, features=X)


def harness(t):
    y, pid, fold, n = t.y, t.pid, t.fold, len(t.y)

    class E:
        @staticmethod
        def fold_splits(tt):
            for f in range(5):
                tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                yield f, [(tr[a], tr[b]) for a, b in GroupKFold(3).split(tr, groups=pid[tr])], (tr, te)

        @staticmethod
        def design(tt, blocks_, a, b):
            x = np.hstack([tt.features[k] for k in blocks_])
            xa_, xb_ = x[a], x[b]
            m, s = xa_.mean(0), xa_.std(0) + 1e-12
            return (xa_ - m) / s, (xb_ - m) / s

        @staticmethod
        def fit_logits(xa, ya, xb, c):
            return LogisticRegression(C=c, max_iter=5000).fit(xa, ya).decision_function(xb)

        @staticmethod
        def fit_arm_fold(tt, blocks_, inner, outer):
            L, oof = np.zeros(len(CS)), np.full((len(CS), n), np.nan)
            for a, b in inner:
                xa, xb = E.design(tt, blocks_, a, b)
                for j, c in enumerate(CS):
                    z = E.fit_logits(xa, y[a], xb, c)
                    oof[j, b] = z
                    L[j] += logloss(y[b], z)
            j = int(np.argmin(L))
            xa, xb = E.design(tt, blocks_, *outer)
            return E.fit_logits(xa, y[outer[0]], xb, CS[j]), oof[j, outer[0]], CS[j]
    return E


def main():
    out = sys.argv[1]
    rows = []
    for regime in ("equal", "unequal", "simpson"):
        for s_id in (0, 6):
            for a_w in (0.0, 0.9):
                for seed in range(3):
                    t0 = time.time()
                    t = make(1000 * seed + 7, 100, s_id, a_w, regime)
                    S, INFO = Q7.run(t, harness(t))
                    W = {k: float(np.nanmean(person_w(t.pid, t.y, s))) for k, s in S.items()}
                    gam = [INFO[f]["CCEA"].get("gam") for f in INFO]
                    Cc = [INFO[f]["CCEA"].get("C") for f in INFO]
                    rows.append(dict(regime=regime, s_id=s_id, a_w=a_w, seed=seed, W=W, ccea_C=Cc, ccea_gam=gam,
                                     seconds=time.time() - t0))
                    print(json.dumps(rows[-1], default=str), flush=True)
                    json.dump(dict(protocol="58_SIMULATION", rows=rows, fails=Q7.FAILS), open(out, "w"), indent=1, default=str)
    print("P58_DONE")


if __name__ == "__main__":
    main()
