"""Protocol 53 (EXPLORATORY optimisation round 1, 153 MDPE development participants; 40-person reserve untouched).
Written and hashed before any outcome. Motivation (CCEA-P1, DECISIONS 2026-12-06): every linear arm selected C = 1e-4, the
lower edge of the E10 grid (1e-4 .. 1), and joint early fusion C2 beat every fusion of specialist logits. Round 1 (i) profiles
the regularisation of every specialist and fusion model on a wide grid, (ii) produces the diagnostic panel, and (iii) tests
joint-space candidates. Every choice is made on inner participant-grouped folds of the outer training participants.

Data, folds, nuisance block, per-block preprocessing and solver: identical to C2 / CCEA-P1 (cerm_p1.load, e10.fold_splits,
e10.design, e10.fit_logits with E10_SOLVER=torch). Blocks: N nuisance, T_b Baichuan-13B, A WavLM-Base+, V CLIP ViT-B/16.

Grid CSF = (1e-7, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100) (C = inverse penalty). A fit that fails the E10
convergence check is recorded and given infinite inner loss (it can never be selected). Selection criterion everywhere: summed
inner 3-fold log-loss, first minimum on the ascending grid (ties -> stronger regularisation).

Arms
  E10 reference arms (frozen grid 1e-4..1): T, A, V, TA, TV, AV, C2                        (C2 reproduces .6208)
  Wide-grid arms (CSF):  TX, AX, VX (specialists), C2X = [N,T,A,V], C2X-noN = [T,A,V] (nuisance block removed)
  BR   block-weighted ridge: standardised block b multiplied by g_b (g_N = g_T = 1; g_A, g_V in (.5, 1, 2)) = block penalty
       1/g_b^2; (g_A, g_V, C) chosen jointly, C restricted to the five CSF values centred on C2X's inner choice of this fold.
       BR contains C2X (g = 1). Budget note: BR searches 9x more settings than C2X; C2X itself has a 12-value grid.
  BRI  BR's selection plus low-rank cross-modal interactions: per block m in {T, A, V} the first K = 8 principal components
       (fitted on the fitting rows only, standardised), all K*K products for TA, TV, AV (192 columns), multiplied by
       g_I in (0, .5, 1, 2) chosen on the same inner folds (g_I = 0 is BR).

PRE-STATED READING: BRI is PROMISING only if BRI - C2 >= +.010 with 95% lower bound > 0 (participant-cluster bootstrap, 2,000
draws, seed 20261206, paired). Otherwise NOT PROMISING. All other contrasts and the diagnostic panel are descriptive:
  C2X - C2, BR - C2X, BRI - BR (which step carries a gain), C2X - C2X-noN (does the nuisance block help or hurt);
  inner-loss profiles and chosen C per arm and fold (interior vs edge);
  block contributions in C2X: W after setting one block to its training mean at prediction time, SD of each block's
  share of the logit; OOF specialist residual correlations; calibration slopes; per-person W dispersion of AX and VX
  against a within-person label-permutation null (reliability heterogeneity across participants).
Aggregates only leave AutoDL.
Usage: p53_joint.py TABLE SPLIT TEXT_DIR LABELS OUT | --synthetic"""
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
G = (.5, 1.0, 2.0)
GI = (0.0, .5, 1.0, 2.0)
K = 8
BOOT, BSEED = 2000, 20261206
SPEC = {"T": ("N", "T_b"), "A": ("N", "A"), "V": ("N", "V"), "TA": ("N", "T_b", "A"), "TV": ("N", "T_b", "V"),
        "AV": ("N", "A", "V"), "C2": ("N", "T_b", "A", "V")}
WIDE = {"TX": ("N", "T_b"), "AX": ("N", "A"), "VX": ("N", "V"), "C2X": ("N", "T_b", "A", "V"), "C2X-noN": ("T_b", "A", "V")}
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


def blocks_xy(t, e10, a, b, names):
    return {blk: e10.design(t, (blk,), a, b) for blk in names}


def assemble(B, names, g=None, I=None, gI=0.0):
    g = g or {}
    xa = [B[n][0] * g.get(n, 1.0) for n in names]
    xb = [B[n][1] * g.get(n, 1.0) for n in names]
    if I is not None and gI > 0:
        xa.append(I[0] * gI)
        xb.append(I[1] * gI)
    return np.hstack(xa), np.hstack(xb)


def pcs(xa, xb, k=K):
    m = xa.mean(0)
    vt = np.linalg.svd(xa - m, full_matrices=False)[2][:k]
    pa, pb = (xa - m) @ vt.T, (xb - m) @ vt.T
    sd = pa.std(0) + 1e-12
    return pa / sd, pb / sd


def interactions(B):
    P = {m: pcs(*B[m]) for m in MODS}
    out = []
    for i, m in enumerate(MODS):
        for n in MODS[i + 1:]:
            out.append(tuple((P[m][j][:, :, None] * P[n][j][:, None, :]).reshape(len(P[m][j]), -1) for j in (0, 1)))
    ia, ib = np.hstack([o[0] for o in out]), np.hstack([o[1] for o in out])
    sd = ia.std(0) + 1e-12
    return ia / sd, ib / sd


def profile(e10, y, cache, names, grid, tag, g=None, I_cache=None, gI=0.0):
    loss = np.zeros(len(grid))
    for (a, b, B), I in zip(cache, I_cache or [None] * len(cache)):
        xa, xb = assemble(B, names, g, I, gI)
        for j, C in enumerate(grid):
            z = fit(e10, xa, y[a], xb, C, f"{tag} C={C}")
            loss[j] += np.inf if z is None else logloss(y[b], z)
    return loss


def select_fold(t, e10, inner, tr, te):
    y = t.y
    allb = ("N",) + MODS
    cache = [(a, b, blocks_xy(t, e10, a, b, allb)) for a, b in inner]
    Bo = blocks_xy(t, e10, tr, te, allb)
    out, info = {}, {"profiles": {}, "chosen_C": {}, "edge": {}}
    # wide-grid profiles and refits
    for arm, names in WIDE.items():
        prof = profile(e10, y, cache, names, CSF, arm)
        j = int(np.argmin(prof))
        info["profiles"][arm] = [float(v) / len(inner) for v in prof]
        info["chosen_C"][arm] = CSF[j]
        info["edge"][arm] = "lower" if j == 0 else "upper" if j == len(CSF) - 1 else "interior"
        xa, xb = assemble(Bo, names)
        if arm == "C2X":  # prediction-time block ablation: one fit, stacked test variants
            var = [xb]
            off = np.cumsum([0] + [Bo[n][1].shape[1] for n in names])
            for i in range(len(names)):
                x0 = xb.copy()
                x0[:, off[i]:off[i + 1]] = 0.0
                var.append(x0)
            z = fit(e10, xa, y[tr], np.vstack(var), CSF[j], "C2X refit")
            zs = np.split(z, len(var))
            out[arm] = zs[0]
            for i, nme in enumerate(names):
                out[f"C2X-drop{nme}"] = zs[i + 1]
            j_c2x = j
        else:
            out[arm] = fit(e10, xa, y[tr], xb, CSF[j], f"{arm} refit")
    # BR: block scales with C near C2X's inner choice
    lo = min(max(j_c2x - 2, 0), len(CSF) - 5)
    cgrid = CSF[lo:lo + 5]
    best = (np.inf, None)
    for gA in G:
        for gV in G:
            g = {"A": gA, "V": gV}
            prof = profile(e10, y, cache, allb, cgrid, f"BR gA={gA} gV={gV}", g)
            k = int(np.argmin(prof))
            if prof[k] < best[0] - 1e-12 or (best[1] is None):
                best = (prof[k], (gA, gV, cgrid[k]))
    gA, gV, C = best[1]
    g = {"A": gA, "V": gV}
    I_cache = [interactions(B) for _, _, B in cache]
    li = np.array([profile(e10, y, cache, allb, (C,), f"BRI gI={gI}", g, I_cache, gI)[0] for gI in GI])
    gI = GI[int(np.argmin(li))]
    xa, xb = assemble(Bo, allb, g)
    out["BR"] = fit(e10, xa, y[tr], xb, C, "BR refit")
    xa, xb = assemble(Bo, allb, g, interactions(Bo), gI)
    out["BRI"] = fit(e10, xa, y[tr], xb, C, "BRI refit")
    info.update(BR=dict(gA=gA, gV=gV, C=C, Cgrid=list(cgrid)), BRI=dict(gI=gI, inner_loss=[float(v) / len(inner) for v in li]))
    return out, info


def person_w(pid, y, s):
    return np.array([roc_auc_score(y[pid == p], s[pid == p]) for p in np.unique(pid) if 0 < y[pid == p].sum() < (pid == p).sum()])


def diagnostics(t, S):
    y, pid = t.y, t.pid
    res = {m: y - expit(S[m]) for m in ("TX", "AX", "VX")}
    corr = {f"{a}-{b}": float(np.corrcoef(res[a], res[b])[0, 1]) for a, b in (("TX", "AX"), ("TX", "VX"), ("AX", "VX"))}
    slope = {m: float(LogisticRegression(C=1e6, max_iter=5000).fit(S[m][:, None], y).coef_[0, 0])
             for m in ("TX", "AX", "VX", "C2", "C2X", "BR", "BRI")}
    share = {}
    for nme in ("N",) + MODS:
        d = S["C2X"] - S[f"C2X-drop{nme}"]
        share[nme] = dict(sd_logit_share=float(d.std()), sd_within_person=float(np.mean([d[pid == p].std() for p in np.unique(pid)])))
    rng = np.random.default_rng(BSEED)
    disp = {}
    for m in ("AX", "VX"):
        w = person_w(pid, y, S[m])
        null = []
        for _ in range(200):
            yy = y.copy()
            for p in np.unique(pid):
                r = np.flatnonzero(pid == p)
                yy[r] = rng.permutation(y[r])
            null.append(person_w(pid, yy, S[m]).std())
        disp[m] = dict(sd_person_W=float(w.std()), null_sd_mean=float(np.mean(null)), null_sd_q95=float(np.quantile(null, .95)))
    return dict(residual_corr=corr, calibration_slope=slope, C2X_block_share=share, person_W_dispersion=disp)


def evaluate(t, S, cq, e11):
    pairs = e11.Pairs(t.pid, t.y, t.duration)
    M = cq.multiplicities(t, np.arange(len(t.y)), BOOT, BSEED)
    D = {k: cq.w_draws(*cq.person_credit(pairs, s), M) for k, s in S.items()}
    ci = lambda d: dict(point=float(d[0]), ci95=[float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))])  # noqa: E731
    res = {k: dict(W=ci(D[k]), pooled_auroc=float(roc_auc_score(t.y, s)), ap=float(average_precision_score(t.y, s)),
                   brier=float(np.mean((expit(s) - t.y) ** 2))) for k, s in S.items()}
    P = {}
    for a, b in [("BRI", "C2"), ("C2X", "C2"), ("BR", "C2X"), ("BRI", "BR"), ("BR", "C2"), ("C2X", "C2X-noN"),
                 ("C2X", "C2X-dropT_b"), ("C2X", "C2X-dropA"), ("C2X", "C2X-dropV"), ("C2X", "C2X-dropN"),
                 ("TX", "T"), ("AX", "A"), ("VX", "V"), ("C2", "T"), ("C2X", "TX")]:
        P[f"{a} - {b}"] = ci(D[a] - D[b])
    p = P["BRI - C2"]
    verdict = "PROMISING" if p["point"] >= .010 and p["ci95"][0] > 0 else "NOT PROMISING"
    return res, P, verdict


def run(t, e10):
    n = len(t.y)
    S, INFO = {}, {}
    for f, inner, (tr, te) in e10.fold_splits(t):
        t0 = time.time()
        out = {k: e10.fit_arm_fold(t, blocks, inner, (tr, te))[0] for k, blocks in SPEC.items()}
        o2, info = select_fold(t, e10, inner, tr, te)
        out.update(o2)
        for k, v in out.items():
            assert v is not None, (k, "outer refit failed to converge")
            S.setdefault(k, np.full(n, np.nan))[te] = v
        info["seconds"] = time.time() - t0
        INFO[f] = info
        print("fold", f, json.dumps({k: info[k] for k in ("chosen_C", "edge", "BR", "BRI", "seconds")}, default=float), flush=True)
    for k, v in S.items():
        assert np.isfinite(v).all(), k
    return S, INFO


def synthetic():
    """Outcome-free engineering check: a cross-modal product carries signal; BRI must pick g_I > 0 and beat C2."""
    rng = np.random.default_rng(0)
    P, Q = 60, 20
    n = P * Q
    pid = np.repeat(np.arange(P), Q)
    X = {b: rng.normal(size=(n, d)) for b, d in (("N", 3), ("T_b", 30), ("A", 20), ("V", 20))}
    fa, fv = rng.normal(size=n), rng.normal(size=n)  # latent factors loading on 10 columns each (top principal component)
    X["A"][:, :10] += 2 * fa[:, None]
    X["V"][:, :10] += 2 * fv[:, None]
    y = (rng.random(n) < expit(.8 * X["T_b"][:, 0] + 2.0 * fa * fv)).astype(int)
    fold = pid % 5

    class E:
        @staticmethod
        def fold_splits(tt):
            from sklearn.model_selection import GroupKFold
            for f in range(5):
                tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                yield f, [(tr[a], tr[b]) for a, b in GroupKFold(3).split(tr, groups=pid[tr])], (tr, te)

        @staticmethod
        def design(tt, blocks, a, b):
            x = np.hstack([X[k] for k in blocks])
            m, s = x[a].mean(0), x[a].std(0) + 1e-12
            return (x[a] - m) / s, (x[b] - m) / s

        @staticmethod
        def fit_logits(xa, ya, xb, c):
            return LogisticRegression(C=c, max_iter=5000).fit(xa, ya).decision_function(xb)

        @staticmethod
        def fit_arm_fold(tt, blocks, inner, outer):
            xa, xb = E.design(tt, blocks, *outer)
            return E.fit_logits(xa, y[outer[0]], xb, 1e-1), None, 1e-1

    t = SimpleNamespace(y=y, pid=pid)
    S, INFO = run(t, E)
    W = {k: round(float(person_w(pid, y, s).mean()), 3) for k, s in S.items()}
    print(W)
    assert W["BRI"] > W["C2"] + .03, W
    assert all(INFO[f]["BRI"]["gI"] > 0 for f in INFO), INFO
    assert W["C2X-dropT_b"] < W["C2X"], W
    print("P53_SYNTHETIC_OK")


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
    res, pairs, verdict = evaluate(t, S, cq, e11)
    json.dump(dict(protocol="53_JOINT_R1", runner_sha256=me, n_answers=int(len(t.y)), n_people=int(len(np.unique(t.pid))),
                   dims={k: int(v.shape[1]) for k, v in t.features.items()}, verdict=verdict, arms=res, pairs=pairs,
                   diagnostics=diagnostics(t, S), fold_info=INFO, convergence_failures=FAILS),
              open(out / "results_P53.json", "w"), indent=1, default=float)
    print("VERDICT", verdict)
    for k, v in res.items():
        print(k, round(v["W"]["point"], 4), v["W"]["ci95"])
    for k, v in pairs.items():
        print(k, round(v["point"], 4), v["ci95"])


if __name__ == "__main__":
    main()
