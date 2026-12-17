"""Protocol 54 (final bounded method round; 153 MDPE development participants; 40-person reserve untouched).
Written and hashed before any outcome of this runner.

Method: modality-specific identity-scatter regularisation (ISR) on within-person evidence.
Every development participant has exactly 9 deceptive of 21 answers, so the between-person component of any feature has
zero sample covariance with the labels. Write the standardised block m as X_m = B_m + D_m (B_m: each row replaced by its
person mean; D_m: within-person deviation). For the solver objective C * sum logloss + 1/2 ||w||^2, the second-order
expansion at w = 0 shows that pooled fitting (C2) equals fitting on D with the additional penalty (C/4) w_m' S_B,m w_m,
S_B,m = B_m'B_m: C2 shrinks every modality along its identity directions by an amount fixed by the data (gamma = 1).
ISR makes this amount a per-modality parameter:
    min_w  C * sum_i logloss(y_i, b + sum_m w_m' d_im)  +  1/2 sum_m w_m' (I + gamma_m (C/4) S_B,m) w_m
implemented by the exact reparameterisation d -> d A_m, A_m = (I + kappa_m S_B,m)^(-1/2), kappa_m = gamma_m C / 4, then a
plain L2 logistic fit (e10.fit_logits, torch float64 L-BFGS). gamma_m = 0: within-person (fixed-effects-like) ridge;
gamma_m = 1: C2's implicit geometry (to second order). Person means use only that person's own answers (label-free);
at test this needs the test person's other interview answers, which the protocol states as a deployment requirement.
S_B is estimated from the fitting rows only. The nuisance block N is centred per person and not identity-penalised.

Data, folds, per-block preprocessing, solver, bootstrap: identical to C2 / P53 (cerm_p1.load, e10.fold_splits,
e10.design per block, e10.fit_logits with E10_SOLVER=torch). Blocks: N, T_b (Baichuan-13B), A (WavLM-Base+), V (CLIP).

Arms (all selections on inner participant-grouped 3-fold splits of the outer training participants; summed inner log-loss;
first minimum on the ascending grid):
  C2    E10 reference (pooled, CS = 1e-4..1)                               reproduces .6208
  C2X   pooled, wide grid CSF (12 values)                                  = P53 C2X
  FE    within-person deviations, gamma = 0, wide grid CSF (12 values)     same budget as C2X
  ISR   within-person deviations, gamma_T in (0, 1), gamma_A, gamma_V in (0, .25, 1, 4), C in the 3 CSF values centred on
        FE's inner choice (96 settings)
  ISR1  gamma = 1 for T, A, V (C2 geometry on deviations), C on the same 3 values   mechanism control
  ISR-dropT_b / -dropA / -dropV / -dropN: refits of ISR without one block, ISR's selected settings (refit increments)

PRE-STATED READING (written before any outcome):
  PRIMARY: ISR is PROMISING only if ISR - C2 >= +.010 with 95% lower bound > 0 (participant-cluster bootstrap, 2,000
  draws, seed 20261206, paired). Otherwise NOT PROMISING.
  MECHANISM (needed for a method claim, in addition to PRIMARY): ISR - ISR1 lower bound > 0 (the per-modality identity
  shrinkage, not centring alone, carries the gain) and ISR - C2X lower bound > 0.
  Descriptive: FE - C2X, C2X - C2, refit increments, fold-wise W, selections, calibration (Brier, ECE 10 bins, slope).
Outputs: results_P54.json (aggregates) and scores_P54.npz (per-answer out-of-fold logits; stays on AutoDL, 0700).
Usage: p54_isr.py TABLE SPLIT TEXT_DIR LABELS OUT | --synthetic"""
import itertools
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CSF = (1e-7, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
GT, GAV = (0.0, 1.0), (0.0, .25, 1.0, 4.0)
BOOT, BSEED = 2000, 20261206
ALLB = ("N", "T_b", "A", "V")
MODS = ("T_b", "A", "V")
FAILS = []


def logloss(y, z):
    return float(np.logaddexp(0.0, np.where(y == 1, -z, z)).mean())


def fit(e10, xa, ya, xb, C, tag):
    try:
        return e10.fit_logits(xa, ya, xb, C)
    except ValueError:
        FAILS.append(dict(tag=tag, C=C))
        return None


def centre(x, pid):
    """Subtract each person's mean over that person's own rows (label-free)."""
    u, inv = np.unique(pid, return_inverse=True)
    s = np.zeros((len(u), x.shape[1]))
    np.add.at(s, inv, x)
    cnt = np.bincount(inv).astype(float)
    return x - (s / cnt[:, None])[inv], s / cnt[:, None], cnt


class Block:
    """One standardised block on (fit rows a, apply rows b): deviations and the SVD of the between-person scatter."""

    def __init__(self, xa, xb, pa, pb):
        self.da, mu, cnt = centre(xa, pa)
        self.db = centre(xb, pb)[0]
        self.xb = xb  # uncentred apply rows, for the inductive scoring control (no apply-person statistics)
        _, s, vt = np.linalg.svd(np.sqrt(cnt)[:, None] * mu, full_matrices=False)  # S_B = V diag(s^2) V'
        keep = s > 1e-10 * max(s.max(), 1e-300)
        self.s2, self.vt = s[keep] ** 2, vt[keep]

    def get(self, gamma, C, ind=False):
        """ind=True applies the same transform to the UNCENTRED apply rows: the score then differs from the centred one
        only by a per-person constant (linear model), so within-person AUROC is unchanged; no apply-person statistic used."""
        db = self.xb if ind else self.db
        if gamma == 0:
            return self.da, db
        f = (1.0 + gamma * C / 4.0 * self.s2) ** -0.5 - 1.0
        tr = lambda d: d + ((d @ self.vt.T) * f) @ self.vt  # noqa: E731  d A, A = I + V (diag(f)) V'
        return tr(self.da), tr(db)


def blocks(t, e10, a, b):
    out = {}
    for n in ALLB:
        xa, xb = e10.design(t, (n,), a, b)
        out[n] = Block(xa, xb, t.pid[a], t.pid[b])
    return out


def assemble(Bk, names, gam, C):
    xa, xb = zip(*[Bk[n].get(0.0 if n == "N" else gam.get(n, 0.0), C) for n in names])
    return np.hstack(xa), np.hstack(xb)


def pooled_cache(t, e10, a, b):
    return e10.design(t, ALLB, a, b)


def select_fold(t, e10, inner, tr, te):
    y = t.y
    cache = [(a, b, blocks(t, e10, a, b)) for a, b in inner]
    pcache = [(a, b, pooled_cache(t, e10, a, b)) for a, b in inner]
    info, out = {}, {}

    def prof_pooled(grid):
        loss = np.zeros(len(grid))
        for a, b, (xa, xb) in pcache:
            for j, C in enumerate(grid):
                z = fit(e10, xa, y[a], xb, C, f"C2X C={C}")
                loss[j] += np.inf if z is None else logloss(y[b], z)
        return loss / len(inner)

    def prof_dev(names, gam, grid, tag):
        loss = np.zeros(len(grid))
        for a, b, Bk in cache:
            for j, C in enumerate(grid):
                xa, xb = assemble(Bk, names, gam, C)
                z = fit(e10, xa, y[a], xb, C, f"{tag} C={C}")
                loss[j] += np.inf if z is None else logloss(y[b], z)
        return loss / len(inner)

    Bo = blocks(t, e10, tr, te)
    # C2X (pooled, wide grid)
    p = prof_pooled(CSF)
    j = int(np.argmin(p))
    xa, xb = pooled_cache(t, e10, tr, te)
    out["C2X"] = fit(e10, xa, y[tr], xb, CSF[j], "C2X refit")
    info["C2X"] = dict(C=CSF[j], edge=edge(j), profile=[float(v) for v in p])
    # FE (gamma = 0, wide grid)
    p = prof_dev(ALLB, {}, CSF, "FE")
    jf = int(np.argmin(p))
    xa, xb = assemble(Bo, ALLB, {}, CSF[jf])
    out["FE"] = fit(e10, xa, y[tr], xb, CSF[jf], "FE refit")
    info["FE"] = dict(C=CSF[jf], edge=edge(jf), profile=[float(v) for v in p])
    # ISR and ISR1: C on the 3 CSF values centred on FE's choice
    lo = min(max(jf - 1, 0), len(CSF) - 3)
    cg = CSF[lo:lo + 3]
    grid, best = [], (np.inf, None)
    for gt, ga, gv in itertools.product(GT, GAV, GAV):
        gam = {"T_b": gt, "A": ga, "V": gv}
        p = prof_dev(ALLB, gam, cg, f"ISR gT={gt} gA={ga} gV={gv}")
        k = int(np.argmin(p))
        grid.append(dict(gT=gt, gA=ga, gV=gv, loss=[float(v) for v in p]))
        if p[k] < best[0] - 1e-12 or best[1] is None:
            best = (p[k], (gam, cg[k]))
    gam, C = best[1]
    xa, xb = assemble(Bo, ALLB, gam, C)
    out["ISR"] = fit(e10, xa, y[tr], xb, C, "ISR refit")
    for nme in ALLB:
        keep = tuple(n for n in ALLB if n != nme)
        xa, xb = assemble(Bo, keep, gam, C)
        out[f"ISR-drop{nme}"] = fit(e10, xa, y[tr], xb, C, f"ISR-drop{nme} refit")
    g1 = {m: 1.0 for m in MODS}
    p1 = prof_dev(ALLB, g1, cg, "ISR1")
    k1 = int(np.argmin(p1))
    xa, xb = assemble(Bo, ALLB, g1, cg[k1])
    out["ISR1"] = fit(e10, xa, y[tr], xb, cg[k1], "ISR1 refit")
    info["ISR"] = dict(gamma=gam, C=C, Cgrid=list(cg), C_edge=("lower" if C == cg[0] and lo > 0 else "interior"),
                       gamma_edge={m: ("upper" if gam[m] == (GT if m == "T_b" else GAV)[-1] else "lower" if gam[m] == 0
                                       else "interior") for m in MODS}, grid=grid)
    info["ISR1"] = dict(C=cg[k1], loss=[float(v) for v in p1])
    return out, info


def edge(j):
    return "lower" if j == 0 else "upper" if j == len(CSF) - 1 else "interior"


def run(t, e10):
    n = len(t.y)
    S, INFO = {}, {}
    for f, inner, (tr, te) in e10.fold_splits(t):
        t0 = time.time()
        out = {"C2": e10.fit_arm_fold(t, ALLB, inner, (tr, te))[0]}
        o2, info = select_fold(t, e10, inner, tr, te)
        out.update(o2)
        for k, v in out.items():
            assert v is not None, (k, "outer refit failed to converge")
            S.setdefault(k, np.full(n, np.nan))[te] = v
        info["seconds"] = time.time() - t0
        INFO[f] = info
        print("fold", f, json.dumps({k: (info[k] if k != "ISR" else {kk: vv for kk, vv in info[k].items() if kk != "grid"})
                                     for k in ("C2X", "FE", "ISR", "ISR1", "seconds")}, default=float), flush=True)
    for k, v in S.items():
        assert np.isfinite(v).all(), k
    return S, INFO


def person_w(pid, y, s):
    return np.array([roc_auc_score(y[pid == p], s[pid == p]) for p in np.unique(pid) if 0 < y[pid == p].sum() < (pid == p).sum()])


def calib(y, s):
    p = expit(s)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    slope = float(LogisticRegression(C=1e6, max_iter=5000).fit(s[:, None], y).coef_[0, 0])
    return dict(brier=float(np.mean((p - y) ** 2)), ece=float(ece), slope=slope)


PAIRS = [("ISR", "C2"), ("ISR", "ISR1"), ("ISR", "C2X"), ("ISR", "FE"), ("FE", "C2X"), ("FE", "C2"), ("ISR1", "C2"),
         ("C2X", "C2"), ("ISR", "ISR-dropT_b"), ("ISR", "ISR-dropA"), ("ISR", "ISR-dropV"), ("ISR", "ISR-dropN")]


def evaluate(t, S, cq, e11):
    pairs = e11.Pairs(t.pid, t.y, t.duration)
    M = cq.multiplicities(t, np.arange(len(t.y)), BOOT, BSEED)
    D = {k: cq.w_draws(*cq.person_credit(pairs, s), M) for k, s in S.items()}
    ci = lambda d: dict(point=float(d[0]), ci95=[float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))])  # noqa: E731
    folds = np.unique(t.fold)
    res = {k: dict(W=ci(D[k]), pooled_auroc=float(roc_auc_score(t.y, s)), ap=float(average_precision_score(t.y, s)),
                   **calib(t.y, s),
                   W_fold=[float(person_w(t.pid[t.fold == f], t.y[t.fold == f], s[t.fold == f]).mean()) for f in folds])
           for k, s in S.items()}
    P = {f"{a} - {b}": ci(D[a] - D[b]) for a, b in PAIRS}
    p, m1, m2 = P["ISR - C2"], P["ISR - ISR1"], P["ISR - C2X"]
    primary = p["point"] >= .010 and p["ci95"][0] > 0
    mech = m1["ci95"][0] > 0 and m2["ci95"][0] > 0
    return res, P, dict(primary="PROMISING" if primary else "NOT PROMISING", mechanism=bool(mech), method_claim=bool(primary and mech))


def synthetic():
    """Outcome-free engineering check. Block A has a large person component along u and within-person label signal
    along the same direction u; pooled fitting shrinks u through S_B, so ISR must choose gamma_A < 1 and beat C2."""
    rng = np.random.default_rng(0)
    P, Q, K = 60, 21, 9
    n = P * Q
    pid = np.repeat(np.arange(P), Q)
    y = np.concatenate([rng.permutation(np.r_[np.ones(K), np.zeros(Q - K)]) for _ in range(P)]).astype(int)
    X = {"N": rng.normal(size=(n, 3)), "T_b": rng.normal(size=(n, 30)), "A": rng.normal(size=(n, 20)), "V": rng.normal(size=(n, 20))}
    X["T_b"][:, 0] += .4 * y
    u = rng.normal(size=20)
    u /= np.linalg.norm(u)
    X["A"] += np.outer(np.repeat(rng.normal(scale=6.0, size=P), Q), u) + np.outer(.9 * y, u)
    fold = pid % 5

    class E:
        @staticmethod
        def fold_splits(tt):
            from sklearn.model_selection import GroupKFold
            for f in range(5):
                tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                yield f, [(tr[a], tr[b]) for a, b in GroupKFold(3).split(tr, groups=pid[tr])], (tr, te)

        @staticmethod
        def design(tt, blocks_, a, b):
            x = np.hstack([X[k] for k in blocks_])
            m, s = x[a].mean(0), x[a].std(0) + 1e-12
            return (x[a] - m) / s, (x[b] - m) / s

        @staticmethod
        def fit_logits(xa, ya, xb, c):
            return LogisticRegression(C=c, max_iter=5000).fit(xa, ya).decision_function(xb)

        @staticmethod
        def fit_arm_fold(tt, blocks_, inner, outer):
            xa, xb = E.design(tt, blocks_, *outer)
            return E.fit_logits(xa, y[outer[0]], xb, 1e-2), None, 1e-2

    # A = I + V diag(f) V' must equal (I + kappa S_B)^(-1/2): check on a small block
    xa = rng.normal(size=(40, 6))
    pa = np.repeat(np.arange(8), 5)
    Bk = Block(xa, xa[:5], pa, pa[:5])
    _, mu, cnt = centre(xa, pa)
    SB = (np.sqrt(cnt)[:, None] * mu).T @ (np.sqrt(cnt)[:, None] * mu)
    w, Vv = np.linalg.eigh(np.eye(6) + .3 / 4 * 2.0 * SB)
    Aref = Vv @ np.diag(w ** -0.5) @ Vv.T
    assert np.allclose(Bk.get(2.0, .3)[0], Bk.da @ Aref, atol=1e-9)
    assert np.allclose(centre(xa, pa)[0].reshape(8, 5, 6).mean(1), 0, atol=1e-12)
    t = SimpleNamespace(y=y, pid=pid, fold=fold)
    S, INFO = run(t, E)
    W = {k: round(float(person_w(pid, y, s).mean()), 3) for k, s in S.items()}
    print(W, {f: INFO[f]["ISR"]["gamma"] for f in INFO})
    assert W["ISR"] > W["C2"] + .03 and W["FE"] > W["C2X"] + .03, W
    assert all(INFO[f]["ISR"]["gamma"]["A"] < 1 for f in INFO), INFO
    assert W["ISR-dropA"] < W["ISR"] - .03, W
    print("P54_SYNTHETIC_OK")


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
    print("n", len(t.y), "dims", {k: v.shape[1] for k, v in t.features.items()}, flush=True)
    S, INFO = run(t, e10)
    np.savez(out / "scores_P54.npz", **{k.replace("-", "_"): v for k, v in S.items()})
    res, pairs, verdict = evaluate(t, S, cq, e11)
    json.dump(dict(protocol="54_ISR", runner_sha256=me, n_answers=int(len(t.y)), n_people=int(len(np.unique(t.pid))),
                   dims={k: int(v.shape[1]) for k, v in t.features.items()}, verdict=verdict, arms=res, pairs=pairs,
                   fold_info=INFO, convergence_failures=FAILS),
              open(out / "results_P54.json", "w"), indent=1, default=float)
    print("VERDICT", verdict)
    for k, v in res.items():
        print(k, round(v["W"]["point"], 4), v["W"]["ci95"], "folds", [round(x, 3) for x in v["W_fold"]])
    for k, v in pairs.items():
        print(k, round(v["point"], 4), v["ci95"])


if __name__ == "__main__":
    main()
