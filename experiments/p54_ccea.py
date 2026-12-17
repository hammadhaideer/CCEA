"""Protocol 54: C2-enhanced CCEA (final bounded method round; 153 MDPE development participants; 40-person reserve untouched).
Written and hashed before any outcome of this runner.

    s_final(x) = s_C2(x) + Delta(x),   Delta = b + w_E' e + w_I' phi + sum_m w_m' d_m A_m(gamma_m)
s_C2 is the actual C2 joint estimator (e10.fit_arm_fold on [N, T_b, A, V]: per-block median imputation and standardisation,
nuisance block, L2 logistic, C chosen by inner log-loss on CS = 1e-4..1). Delta is a residual evidence model fitted by L2
logistic regression with s_C2 as a FIXED OFFSET (coefficient 1), penalty 1/2 ||w||^2 against C_D * sum logloss; C_D plays
the role of the residual scale lambda (small C_D shrinks Delta to 0, i.e. back to C2). Residual groups:
  E   cross-fitted specialist evidence e = (s_T, s_A, s_V) (E10 specialists [N, m]), standardised on the fitting rows;
  I   low-rank cross-modal interactions: top-8 principal components per modality (fitting rows), all products for
      T-A, T-V, A-V (192 columns), scaled by g_I;
  W   within-person identity-decoupled evidence: per-person deviations d_m of each standardised block (person means from
      the person's own answers, label-free) reparameterised by A_m = (I + gamma_m (C_D/4) S_B,m)^(-1/2), S_B,m the
      between-person scatter of the fitting rows. Rationale (local, second order at zero logits, one block at a time): every
      development participant has 9 of 21 answers deceptive, so the between-person component has zero sample covariance
      with the labels and, to second order, pooled fitting acts as a fit on deviations with the extra objective term
      (C/8) w' S_B w, i.e. penalty matrix (C/4) S_B under the 1/2 w'Mw convention (gamma = 1). This is a blockwise
      approximation: it ignores cross-modality and nuisance cross terms of the joint C2 design and the p(1-p) weighting at a
      nonzero offset, so CCEA-g1 is a mechanism control, not an exact copy of C2's geometry. The residual's own C_D is used
      inside kappa (consistent with the residual's penalty), not C2's C. Video (74% of
      standardised variance between persons) and audio (42%) are shrunk most; text (12%) least. W lets the residual use the
      within-person evidence that C2's implicit penalty suppresses, with a per-modality amount gamma_m.
Nesting. Outer: 5 participant folds (e10.fold_splits). The offsets used to TRAIN Delta are cross-fitted: on the outer
training rows, the inner out-of-fold C2 / specialist logits of e10.fit_arm_fold; inside each inner split (a, b), inner-inner
out-of-fold logits on a (participant-grouped 3-fold, C fixed at the outer arm's choice) and a-fitted logits on b. All
residual settings are chosen by summed inner log-loss of s_C2 + Delta on b. Shortcut stated: inside inner splits the C of
C2 and of each specialist is fixed at the value chosen on the outer training rows (one scalar per arm, no outer-test data).
That scalar was itself chosen with the inner validation labels, so base-model hyper-parameter selection is not fully nested
with respect to the residual's inner losses (coefficients are; selection may be mildly optimistic). The outer test fold is
untouched by every selection. Person centring (amendment after independent review 2026-12-06): the W group centres the apply
rows by each apply person's own feature mean (label-free, transductive within a person's interview). Because Delta is
linear, this changes each test person's scores by one constant, so within-person AUROC is identical with or without it;
the inductive control CCEA-IND scores the test rows with the same fitted model and NO apply-person statistic (uncentred
rows through the same A_m) and must reproduce CCEA's W; pooled AUROC, AP and calibration are reported for both. The free
intercept of Delta shifts all scores by one constant (W-invariant).

Arms
  C2         reference (reproduces .6208)
  STACK      C2 + Delta(E)                                    6 settings  (C_D)
  LR         C2 + Delta(I, g_I = 1)                           6 settings
  ADAPT      C2 + Delta(W), gamma_T in (0, 1), gamma_A, gamma_V in (0, 1, 4)    108 settings
  CCEA       C2 + Delta(E, W(gamma from ADAPT), g_I * I), g_I in (0, .5, 1)    18 settings   (full C2-enhanced CCEA)
  CCEA-g1    CCEA with gamma = 1 for every modality (C2's own identity geometry; mechanism control), refit
  CCEA-noW / -noE / -noI     refits without one residual group, CCEA's selected settings
  CCEA-noT / -noA / -noV     refits without one modality in every residual group (E column, W block, I products)
C_D grid CR = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1). Budget note: C2 selects among 6 settings; every residual arm is
selected only on inner splits, so its larger budget cannot use outer-test outcomes.

PRE-STATED READING (written before any outcome):
  PRIMARY: CCEA is PROMISING only if CCEA - C2 >= +.010 with 95% lower bound > 0 (participant-cluster bootstrap, 2,000
  draws, seed 20261206, paired). Otherwise NOT PROMISING.
  METHOD CLAIM additionally needs CCEA - STACK lower bound > 0 and CCEA - CCEA-noW lower bound > 0 (the conditional
  within-person evidence, not specialist stacking, carries the gain).
  Descriptive: every other contrast, fold-wise W, selections, calibration (Brier, ECE, slope), modality refit drops.
  Robustness (descriptive): C2 and CCEA with one modality missing at test (MISS-m, training-median imputation) or swapped
  with another test answer's features (SWAP-m: unrestricted uniform permutation of the test rows, fixed points and
  same-person swaps allowed; nuisance fields stay with the recipient). Weights are refitted on identical training rows with
  identical settings (deterministic float64 L-BFGS); the run records the max |difference| of an unperturbed C2 refit and a
  repeated CCEA refit against the originals as a check. Parameter counts and residual fit time.
  CCEA-P1 (protocol 40) is reported from its own frozen file (W .6125); its scores were not saved, so no paired contrast.
Outputs: results_P54.json (aggregates), scores_P54.npz (per-answer out-of-fold logits; AutoDL only, 0700).
Usage: p54_ccea.py TABLE SPLIT TEXT_DIR LABELS OUT | --synthetic"""
import itertools
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p53_joint import pcs  # noqa: E402
from p54_isr import Block, calib, logloss, person_w  # noqa: E402

CR = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
GT, GAV, GI = (0.0, 1.0), (0.0, 1.0, 4.0), (0.0, .5, 1.0)
BOOT, BSEED = 2000, 20261206
ALLB = ("N", "T_b", "A", "V")
MODS = ("T_b", "A", "V")
SPEC = {m: ("N", m) for m in MODS}
FAILS = []
TOL = 1e-5


def fit_offset(xa, ya, oa, xb, ob, c, tag):
    """L2 logistic with fixed offset: C * sum logloss(y, o + x w + b) + 1/2 ||w||^2. Returns o_b + x_b w + b."""
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64, device=dev)  # noqa: E731
    xa_, xb_, ya_, oa_, ob_ = T(xa), T(xb), T(ya), T(oa), T(ob)
    w = torch.zeros(xa_.shape[1], dtype=torch.float64, device=dev, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=10000, tolerance_grad=1e-9, tolerance_change=1e-14, history_size=50,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = oa_ + xa_ @ w + b
        loss = c * (torch.nn.functional.softplus(z) - ya_ * z).sum() + 0.5 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    opt.zero_grad()
    z = oa_ + xa_ @ w + b  # gradient recomputed explicitly at the returned parameters
    (c * (torch.nn.functional.softplus(z) - ya_ * z).sum() + 0.5 * (w * w).sum()).backward()
    gn = max(float(w.grad.abs().max()), float(b.grad.abs().max()))
    if not np.isfinite(gn) or gn > TOL or not bool(torch.isfinite(w).all()):
        FAILS.append(dict(tag=tag, C=c))
        return None
    with torch.no_grad():
        return (ob_ + xb_ @ w + b).cpu().numpy()


def crossfit(t, e10, blocks, a, b, C):
    """Out-of-fold logits on a (participant-grouped 3-fold inside a) and a-fitted logits on b, at fixed C."""
    oof = np.full(len(a), np.nan)
    for i, j in GroupKFold(3).split(a, groups=t.pid[a]):
        xa, xb = e10.design(t, blocks, a[i], a[j])
        oof[j] = e10.fit_logits(xa, t.y[a[i]], xb, C)
    xa, xb = e10.design(t, blocks, a, b)
    return oof, e10.fit_logits(xa, t.y[a], xb, C)


class Resid:
    """Residual design for one (fit rows a, apply rows b): offsets, E, I, W blocks."""

    def __init__(self, t, e10, a, b, off, ev):
        self.oa, self.ob = off
        ea, eb = np.column_stack([ev[m][0] for m in MODS]), np.column_stack([ev[m][1] for m in MODS])
        mu, sd = ea.mean(0), ea.std(0) + 1e-12
        self.E = ((ea - mu) / sd, (eb - mu) / sd)
        P = {m: pcs(*e10.design(t, (m,), a, b)) for m in MODS}
        self.I = {}
        for i, m in enumerate(MODS):
            for n in MODS[i + 1:]:
                self.I[(m, n)] = tuple((P[m][j][:, :, None] * P[n][j][:, None, :]).reshape(len(P[m][j]), -1) for j in (0, 1))
        self.W = {m: Block(*e10.design(t, (m,), a, b), t.pid[a], t.pid[b]) for m in MODS}

    def X(self, C, use=("E", "I", "W"), gam=None, gI=1.0, mods=MODS, ind=False):
        gam = gam or {}
        xa, xb = [], []
        if "E" in use:
            k = [MODS.index(m) for m in mods]
            xa.append(self.E[0][:, k]); xb.append(self.E[1][:, k])
        if "I" in use and gI > 0:
            pr = [v for (m, n), v in self.I.items() if m in mods and n in mods]
            if pr:
                ia, ib = np.hstack([p[0] for p in pr]), np.hstack([p[1] for p in pr])
                sd = ia.std(0) + 1e-12
                xa.append(ia / sd * gI); xb.append(ib / sd * gI)
        if "W" in use:
            for m in mods:
                da, db = self.W[m].get(gam.get(m, 0.0), C, ind)
                xa.append(da); xb.append(db)
        if not xa:
            return np.zeros((len(self.oa), 1)), np.zeros((len(self.ob), 1))
        return np.hstack(xa), np.hstack(xb)


def select_fold(t, e10, inner, tr, te, Cs):
    y = t.y
    caches = []
    for a, b in inner:
        off = crossfit(t, e10, ALLB, a, b, Cs["C2"])
        ev = {m: crossfit(t, e10, SPEC[m], a, b, Cs[m]) for m in MODS}
        caches.append((a, b, Resid(t, e10, a, b, off, ev)))

    def loss(settings, tag):
        L = np.zeros(len(settings))
        for a, b, R in caches:
            for j, (C, kw) in enumerate(settings):
                xa, xb = R.X(C, **kw)
                z = fit_offset(xa, y[a], R.oa, xb, R.ob, C, tag)
                L[j] += np.inf if z is None else logloss(y[b], z)
        return L / len(inner)

    info, sel = {}, {}

    def choose(name, settings):
        L = loss(settings, name)
        j = int(np.argmin(L))
        sel[name] = settings[j]
        info[name] = dict(C=settings[j][0], **{k: v for k, v in settings[j][1].items() if k != "use"},
                          C_edge=("lower" if settings[j][0] == CR[0] else "upper" if settings[j][0] == CR[-1] else "interior"),
                          n_settings=len(settings), min_inner_loss=float(L[j]), n_nonfinite=int((~np.isfinite(L)).sum()))

    choose("STACK", [(C, dict(use=("E",))) for C in CR])
    choose("LR", [(C, dict(use=("I",), gI=1.0)) for C in CR])
    choose("ADAPT", [(C, dict(use=("W",), gam={"T_b": gt, "A": ga, "V": gv}))
                     for gt, ga, gv in itertools.product(GT, GAV, GAV) for C in CR])
    gam = sel["ADAPT"][1]["gam"]
    choose("CCEA", [(C, dict(use=("E", "I", "W"), gam=gam, gI=g)) for g in GI for C in CR])
    return sel, info


def run(t, e10):
    n = len(t.y)
    S, INFO = {}, {}
    for f, inner, (tr, te) in e10.fold_splits(t):
        t0 = time.time()
        z2, oof2, c2 = e10.fit_arm_fold(t, ALLB, inner, (tr, te))
        sp = {m: e10.fit_arm_fold(t, SPEC[m], inner, (tr, te)) for m in MODS}
        Cs = {"C2": c2, **{m: sp[m][2] for m in MODS}}
        sel, info = select_fold(t, e10, inner, tr, te, Cs)
        R = Resid(t, e10, tr, te, (oof2, z2), {m: (sp[m][1], sp[m][0]) for m in MODS})
        out = {"C2": z2}

        def refit(name, C, kw):
            xa, xb = R.X(C, **kw)
            out[name] = fit_offset(xa, t.y[tr], R.oa, xb, R.ob, C, f"{name} refit")

        for name in ("STACK", "LR", "ADAPT", "CCEA"):
            refit(name, *sel[name])
        C, kw = sel["CCEA"]
        refit("CCEA-IND", C, {**kw, "ind": True})
        xa, xb = e10.design(t, ALLB, tr, te)
        zc = e10.fit_logits(xa, t.y[tr], xb, Cs["C2"])
        xa, xb = R.X(C, **kw)
        zr = fit_offset(xa, t.y[tr], R.oa, xb, R.ob, C, "CCEA repeat")
        info["refit_check"] = dict(C2_max_abs=float(np.abs(zc - z2).max()),
                                   CCEA_max_abs=float(np.abs(zr - out["CCEA"]).max()) if zr is not None else None)
        refit("CCEA-g1", C, {**kw, "gam": {m: 1.0 for m in MODS}})
        for g in ("W", "E", "I"):
            refit(f"CCEA-no{g}", C, {**kw, "use": tuple(u for u in kw["use"] if u != g)})
        for m in MODS:
            refit(f"CCEA-no{m}", C, {**kw, "mods": tuple(k for k in MODS if k != m)})
        # test-time robustness (training rows unchanged, so every fitted weight is unchanged; settings as selected):
        # MISS-m: modality m absent for the test answers (NaN -> the pipeline's training-median imputation);
        # SWAP-m: modality m replaced by the features of a randomly drawn other test answer (fixed seed).
        rng = np.random.default_rng(BSEED + int(f))
        for kind in ("MISS", "SWAP"):
            for m in MODS:
                tt = SimpleNamespace(**vars(t))
                tt.features = dict(t.features)
                x = t.features[m].astype(float).copy()
                x[te] = np.nan if kind == "MISS" else t.features[m][te[rng.permutation(len(te))]]
                tt.features[m] = x
                xa, xb = e10.design(tt, ALLB, tr, te)
                zc2 = e10.fit_logits(xa, t.y[tr], xb, Cs["C2"])
                evm = {}
                for k in MODS:
                    xa, xb = e10.design(tt, SPEC[k], tr, te)
                    evm[k] = (sp[k][1], e10.fit_logits(xa, t.y[tr], xb, Cs[k]))
                Rm = Resid(tt, e10, tr, te, (oof2, zc2), evm)
                xa, xb = Rm.X(C, **kw)
                out[f"C2-{kind}{m}"] = zc2
                out[f"CCEA-{kind}{m}"] = fit_offset(xa, t.y[tr], Rm.oa, xb, Rm.ob, C, f"CCEA-{kind}{m} refit")
        xa, xb = R.X(C, **kw)
        t1 = time.time()
        fit_offset(xa, t.y[tr], R.oa, xb, R.ob, C, "timing")
        info["cost"] = dict(C2_params=int(e10.design(t, ALLB, tr, te)[0].shape[1] + 1), residual_params=int(xa.shape[1] + 1),
                            specialist_params=int(sum(e10.design(t, SPEC[k], tr, te)[0].shape[1] + 1 for k in MODS)),
                            residual_fit_seconds=time.time() - t1, n_train=int(len(tr)), n_test=int(len(te)))
        for k, v in out.items():
            assert v is not None, (k, "outer refit failed to converge")
            S.setdefault(k, np.full(n, np.nan))[te] = v
        info.update(C_outer=Cs, seconds=time.time() - t0)
        INFO[f] = info
        print("fold", f, json.dumps(info, default=float), flush=True)
    for k, v in S.items():
        assert np.isfinite(v).all(), k
    return S, INFO


PAIRS = [("CCEA", "C2"), ("CCEA", "STACK"), ("CCEA", "CCEA-noW"), ("CCEA-IND", "C2"), ("CCEA-IND", "CCEA"), ("CCEA", "LR"), ("CCEA", "ADAPT"), ("CCEA", "CCEA-g1"),
         ("CCEA", "CCEA-noE"), ("CCEA", "CCEA-noI"), ("CCEA", "CCEA-noT_b"), ("CCEA", "CCEA-noA"), ("CCEA", "CCEA-noV"),
         ("STACK", "C2"), ("LR", "C2"), ("ADAPT", "C2")] + \
        [(f"CCEA-{k}{m}", f"C2-{k}{m}") for k in ("MISS", "SWAP") for m in MODS] + \
        [(f"{a}-{k}{m}", a) for a in ("C2", "CCEA") for k in ("MISS", "SWAP") for m in MODS]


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
    p = P["CCEA - C2"]
    primary = p["point"] >= .010 and p["ci95"][0] > 0
    claim = primary and P["CCEA - STACK"]["ci95"][0] > 0 and P["CCEA - CCEA-noW"]["ci95"][0] > 0
    return res, P, dict(primary="PROMISING" if primary else "NOT PROMISING", method_claim=bool(claim))


def synthetic():
    """Outcome-free engineering check: block A carries within-person signal along its identity direction, which the pooled
    C2 fit shrinks; CCEA must beat C2 and the W group must carry the gain."""
    rng = np.random.default_rng(0)
    P, Q, K = 60, 21, 9
    n = P * Q
    pid = np.repeat(np.arange(P), Q)
    y = np.concatenate([rng.permutation(np.r_[np.ones(K), np.zeros(Q - K)]) for _ in range(P)]).astype(int)
    X = {"N": rng.normal(size=(n, 3)), "T_b": rng.normal(size=(n, 30)), "A": rng.normal(size=(n, 20)), "V": rng.normal(size=(n, 20))}
    X["T_b"][:, 0] += .5 * y
    u = rng.normal(size=20)
    u /= np.linalg.norm(u)
    X["A"] += np.outer(np.repeat(rng.normal(scale=6.0, size=P), Q), u) + np.outer(.9 * y, u)
    fold = pid % 5
    CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)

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
            med = np.nanmedian(xa_, 0)
            xb_ = np.where(np.isnan(xb_), med, xb_)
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

    # offset fit with zero features and huge penalty returns the offset (+ intercept)
    o = rng.normal(size=50)
    z = fit_offset(np.zeros((50, 1)), (rng.random(50) < .5).astype(float), o, np.zeros((5, 1)), o[:5], 1e-8, "chk")
    assert np.allclose(z - o[:5], (z - o[:5])[0], atol=1e-9)
    t = SimpleNamespace(y=y, pid=pid, fold=fold, features=X)
    S, INFO = run(t, E)
    W = {k: round(float(person_w(pid, y, s).mean()), 3) for k, s in S.items()}
    print(W, {f: (INFO[f]["ADAPT"].get("gam"), INFO[f]["CCEA"].get("gI")) for f in INFO})
    assert W["CCEA"] > W["C2"] + .03 and W["CCEA"] > W["STACK"] + .03 and W["CCEA"] > W["CCEA-noW"] + .03, W
    assert W["CCEA-noA"] < W["CCEA"] - .03, W
    assert abs(person_w(pid, y, S["CCEA-IND"]).mean() - person_w(pid, y, S["CCEA"]).mean()) < 1e-9, "inductive W differs"
    assert max(v["refit_check"]["C2_max_abs"] for v in INFO.values()) < 1e-6, "C2 refit differs"
    assert max(v["refit_check"]["CCEA_max_abs"] for v in INFO.values()) < 1e-8, "CCEA refit not deterministic"
    print("P54_CCEA_SYNTHETIC_OK")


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
    import hashlib
    import platform
    import sklearn
    import torch
    def h(q):  # file: sha256 of bytes; directory: sha256 over sorted (relative name, file sha256)
        q = Path(q)
        if q.is_file():
            return hashlib.sha256(q.read_bytes()).hexdigest()
        return hashlib.sha256("".join(f"{r.relative_to(q)}:{h(r)};" for r in sorted(q.rglob("*")) if r.is_file()).encode()).hexdigest()
    me = h(__file__)
    here = Path(__file__).parent
    manifest = dict(code={q: h(here / q) for q in ("p54_ccea.py", "p54_isr.py", "p53_joint.py", "e10_text_acoustic.py",
                                                   "cerm_p1.py", "cqi_p1.py", "e11_at_b1.py", "e9_audio_increment.py")
                          if (here / q).exists()} | {"e9.E1": h(e10.e9.E1)},
                    inputs={"table": h(table), "split": h(split), "labels": h(labels),
                            "text_dir_files": len(list(Path(text_dir).iterdir()))},
                    software=dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                                  torch=torch.__version__, cuda=torch.version.cuda,
                                  device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                                  E10_SOLVER=os.environ.get("E10_SOLVER")),
                    seeds=dict(bootstrap=BSEED, swap="BSEED + fold"), cmd=sys.argv, out=str(out))
    t = R.load(SimpleNamespace(table=Path(table), split=Path(split), text_dir=Path(text_dir), labels=Path(labels)))
    print("n", len(t.y), "dims", {k: v.shape[1] for k, v in t.features.items()}, flush=True)
    u, c = np.unique(t.pid, return_counts=True)
    k = np.array([t.y[t.pid == q].sum() for q in u])
    assert all(len(np.unique(t.fold[t.pid == q])) == 1 for q in u), "participant in more than one outer fold"
    manifest["data_checks"] = dict(people=int(len(u)), answers_per_person=sorted(set(c.tolist())),
                                   deceptive_per_person=sorted(set(k.tolist())))
    S, INFO = run(t, e10)
    np.savez(out / "scores_P54.npz", **{k.replace("-", "_"): v for k, v in S.items()})
    res, pairs, verdict = evaluate(t, S, cq, e11)
    json.dump(dict(protocol="54_C2_ENHANCED_CCEA", runner_sha256=me, n_answers=int(len(t.y)), n_people=int(len(np.unique(t.pid))),
                   dims={k: int(v.shape[1]) for k, v in t.features.items()}, verdict=verdict, arms=res, pairs=pairs,
                   fold_info=INFO, convergence_failures=FAILS, manifest=manifest),
              open(out / "results_P54.json", "w"), indent=1, default=float)
    print("VERDICT", verdict)
    for k, v in res.items():
        print(k, round(v["W"]["point"], 4), v["W"]["ci95"], "folds", [round(x, 3) for x in v["W_fold"]])
    for k, v in pairs.items():
        print(k, round(v["point"], 4), v["ci95"])


if __name__ == "__main__":
    main()
