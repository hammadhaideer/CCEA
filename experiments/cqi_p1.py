"""CQI-P1 (protocol 19): Companion-Question Invariance pilot on cached MDPE development features.
Usage: cqi_p1.py TABLE.npz SPLIT.csv TEXT_DIR LABELS_DIR QUESTIONS.txt OUT_DIR [--jobs N] [--preflight]
Reads development keys only (E11 allow-list loaders); never opens reserve files."""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e10_text_acoustic as e10  # noqa: E402
import e11_at_b1 as e11  # noqa: E402

PILOT_PER_FOLD = 12
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
N_SHAM, N_PERM, N_RAND, N_SHUFFLE, N_DONOR = 49, 19, 19, 19, 49
FIT_SEED, CONTROL_SEED, BOOT_SEED = 20261125, 20261126, 20261127
BOOT = 10000
LEVEL = 0.90
V_TOL = 1e-12
SE_TOL = 1e-12  # bootstrap SE at or below this is zero (floating point); family unevaluable
DEADLINE_SECONDS = 12 * 3600
_T0 = time.time()


class ResourceIndeterminate(RuntimeError):
    pass


def check_deadline(stage):
    if time.time() - _T0 > DEADLINE_SECONDS:
        raise ResourceIndeterminate(f"12-hour limit exceeded at {stage}")
QUESTIONS = np.arange(4, 25)
BLOCKS = ("T", "A", "V")


# ----------------------------------------------------------------------------- data
def pilot_people(table):
    keep = []
    for f in range(5):
        people = np.unique(table.pid[table.fold == f])
        ranked = sorted(people, key=lambda p: hashlib.sha256(f"cqi-pilot-v1:{int(p)}".encode()).hexdigest())
        keep += ranked[:PILOT_PER_FOLD]
    return np.array(sorted(keep))


def load(args):
    table = e11.read_table(args.table, args.split, args.text_dir)  # validates the full development grid; no labels read
    with np.load(args.table, allow_pickle=False) as z:
        sel = np.isin(z["qid"].astype(int), QUESTIONS)
        if not np.array_equal(z["pid"][sel].astype(int), table.pid) or not np.array_equal(z["qid"][sel].astype(int), table.qid):
            raise ValueError("ViT rows do not align with the loaded table")
        vit = z["VG_VIT"][sel].astype(float)
    feats = dict(table.features)
    feats["V"] = vit
    feats["D"] = np.log(np.maximum(table.duration, 1e-3))[:, None]  # descriptive duration-only arm
    table = replace(table, features=feats)
    rows = np.flatnonzero(np.isin(table.pid, pilot_people(table)))  # selection uses pid and fold only
    sub = e10.Table(table.pid[rows], table.order[rows], table.qid[rows], None, table.fold[rows],
                    table.duration[rows], table.chars[rows], {k: v[rows] for k, v in table.features.items()})
    sub = e11.read_labels(sub, args.labels)  # assignment read for the 60 pilot people only
    per = [len(np.unique(sub.pid[sub.fold == f])) for f in range(5)]
    if per != [PILOT_PER_FOLD] * 5 or len(sub.y) != 5 * PILOT_PER_FOLD * len(QUESTIONS):
        raise ValueError(f"pilot grid invalid: {per}")
    return sub


def questions(path):
    qs = [l.rstrip("\n") for l in open(path, encoding="utf-8")]
    if len(qs) != 24:
        raise ValueError("expected 24 Appendix C questions")
    return qs


# ----------------------------------------------------------------------------- prompt kernel
def kernel(texts, train_q):
    """Word uni+bigram TF-IDF (sublinear tf, smoothed idf) fitted on training prompts; cosine; 25x25 indexable by qid."""
    toks = {q: re.sub(r"[^a-z0-9 ]+", " ", texts[q - 1].lower()).split() for q in range(1, 25)}
    grams = {q: t + [a + " " + b for a, b in zip(t, t[1:])] for q, t in toks.items()}
    vocab = sorted({g for q in train_q for g in grams[q]})
    index = {g: i for i, g in enumerate(vocab)}
    df = np.zeros(len(vocab))
    for q in train_q:
        for g in set(grams[q]):
            df[index[g]] += 1
    idf = np.log((1 + len(train_q)) / (1 + df)) + 1
    K = np.zeros((25, 25))
    vec = {}
    for q in range(1, 25):
        v = np.zeros(len(vocab))
        for g in grams[q]:
            if g in index:
                v[index[g]] += 1
        v = np.where(v > 0, 1 + np.log(np.maximum(v, 1)), 0) * idf
        n = np.linalg.norm(v)
        vec[q] = v / n if n > 0 else v
    for q in range(1, 25):
        for r in range(1, 25):
            K[q, r] = vec[q] @ vec[r]
    return K


# ----------------------------------------------------------------------------- preprocessing
def prep(table, blocks, train, test):
    """E9-style median impute + standardise on training rows, drop constant columns, scale block by 1/sqrt(dim)."""
    outs_tr, outs_te, slices, start = [], [], {}, 0
    for b in blocks:
        x = table.features["T_b" if b == "T" else b]
        a, c = x[train].astype(float), x[test].astype(float)
        a[~np.isfinite(a)] = np.nan
        c[~np.isfinite(c)] = np.nan
        has = np.isfinite(a).any(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.where(has, np.nanmedian(np.where(has, a, 0.0), axis=0), 0.0)
        a = np.where(np.isfinite(a), a, med)
        c = np.where(np.isfinite(c), c, med)
        mu, sd = a.mean(0), a.std(0)
        keep = has & (sd > 1e-12)
        if not keep.any():
            raise ValueError(f"block {b} has no varying training coordinate (unevaluable)")
        a = (a[:, keep] - mu[keep]) / sd[keep]
        c = (c[:, keep] - mu[keep]) / sd[keep]
        s = np.sqrt(keep.sum())
        outs_tr.append(a / s)
        outs_te.append(c / s)
        slices[b] = slice(start, start + keep.sum())
        start += keep.sum()
    return np.hstack(outs_tr), np.hstack(outs_te), slices


# ----------------------------------------------------------------------------- exposure and displacement
def displacement(x, pid, qid, y, K, train_q, sham_seed=None):
    """b_a = mean over people of mean over same-assignment pairs of Z (x_q - x_s). Returns B (d x 2), support stats.
    sham_seed: if given, companion assignments come from a per-person random ordering seeded by (seed, pid) (k kept)."""
    d = x.shape[1]
    B = np.zeros((d, 2))
    n_people = np.zeros(2)
    pairs_total = np.zeros(2)
    pairs_v = np.zeros(2)
    tq = np.asarray(sorted(train_q))
    for p in np.unique(pid):
        rows = np.flatnonzero((pid == p) & np.isin(qid, tq))
        qs = qid[rows]
        R = dict(zip(qs, y[rows]))
        order = list(np.random.default_rng([int(sham_seed), int(p)]).permutation(qs)) if sham_seed is not None else None
        for a in (0, 1):
            focal = [q for q in qs if R[q] == a]
            weights = {}
            npairs = 0
            for i in range(len(focal)):
                for j in range(i + 1, len(focal)):
                    q, s = focal[i], focal[j]
                    D = [r for r in qs if r != q and r != s]
                    m = len(D)
                    k = sum(R[r] for r in D)
                    if order is not None:
                        ranked = [r for r in order if r in D][:k]
                        Rd = np.array([1.0 if r in ranked else 0.0 for r in D])
                    else:
                        Rd = np.array([float(R[r]) for r in D])
                    h = np.array([K[q, r] - K[s, r] for r in D])
                    h = h - h.mean()
                    V = k * (m - k) / (m * (m - 1)) * (h @ h) if m > 1 else 0.0
                    npairs += 1
                    pairs_total[a] += 1
                    if not np.isfinite(V):
                        raise ValueError("non-finite exposure variance")
                    if V <= V_TOL:  # protocol 19 s.2: V <= 1e-12 is floating-point zero
                        continue
                    pairs_v[a] += 1
                    Z = h @ (Rd - k / m) / np.sqrt(V)
                    weights[q] = weights.get(q, 0.0) + Z
                    weights[s] = weights.get(s, 0.0) - Z
            if npairs:
                n_people[a] += 1
                idx = {q: r for q, r in zip(qs, rows)}
                vec = np.zeros(d)
                for q, w in weights.items():
                    vec += w * x[idx[q]]
                B[:, a] += vec / npairs
    B = B / np.maximum(n_people, 1)
    return B, dict(people=n_people.tolist(), pairs=pairs_total.tolist(), pairs_v_pos=pairs_v.tolist())


def person_moment(x, pid, qid, y, K, train_q):
    """Per-person class-wise mean of Z (x_q - x_s), for held-out replication. Returns {pid: (m0 or None, m1 or None)}."""
    out = {}
    for p in np.unique(pid):
        sel = pid == p
        B, st = displacement(x[sel], pid[sel], qid[sel], y[sel], K, train_q)
        out[p] = tuple(B[:, a] if st["people"][a] else None for a in (0, 1))
    return out


def basis(B, tol=1e-8):
    u, s, _ = np.linalg.svd(B, full_matrices=False)
    keep = s > tol * max(s.max(), 1e-300) if s.size else []
    return u[:, keep]


def project(x, U):
    return x - (x @ U) @ U.T if U.shape[1] else x


# ----------------------------------------------------------------------------- logistic fits
def pw(pid):
    _, inv, cnt = np.unique(pid, return_inverse=True, return_counts=True)
    return 1.0 / (len(cnt) * cnt[inv])


def fit_weighted(x, y, w, lam):
    m = LogisticRegression(C=1.0 / lam, solver="lbfgs", max_iter=5000, tol=1e-7)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            m.fit(x, y, sample_weight=w)  # weights sum to 1: objective = sum_i w_i loss_i + (lam/2)||beta||^2
        except ConvergenceWarning:
            raise ValueError("logistic regression failed to converge") from None
    return m


def wlogloss(y, s, w):
    return float(np.sum(w * np.logaddexp(0, np.where(y == 1, -s, s))) / np.sum(w))


def cqi_design(table, blocks, train, test, mode, K, train_q, seed=None):
    """Returns projected train/test design, the basis, support stats and raw (unprojected) matrices."""
    xtr, xte, slices = prep(table, blocks, train, test)
    stats = None
    if mode == "none":
        U = np.zeros((xtr.shape[1], 0))
    elif mode == "random":
        Breal, stats = displacement(xtr, table.pid[train], table.qid[train], table.y[train], K, train_q)
        r = basis(Breal).shape[1]  # rank-matched to the real CQI constraint of this same partition
        U = (np.linalg.qr(np.random.default_rng(seed).standard_normal((xtr.shape[1], r)))[0] if r
             else np.zeros((xtr.shape[1], 0)))
    else:
        B, stats = displacement(xtr, table.pid[train], table.qid[train], table.y[train],
                                K, train_q, sham_seed=seed if mode == "sham" else None)
        if mode == "modalitywise":
            cols = []
            for b, sl in slices.items():
                Bb = np.zeros_like(B)
                Bb[sl] = B[sl]
                cols.append(basis(Bb))
            U = np.hstack(cols) if cols else np.zeros((xtr.shape[1], 0))
            U = np.linalg.qr(U)[0] if U.shape[1] else U
        else:
            U = basis(B)
    return project(xtr, U), project(xte, U), U, stats, (xtr, xte, slices)


def fit_cqi(table, train, test, inner, mode="real", blocks=BLOCKS, K=None, train_q=None, rng_seed=None, perm=None):
    """Inner-selected lambda; returns test scores, inner OOF scores (selected lambda) on train, model pieces."""
    if perm is not None:
        K = K[np.ix_(perm, perm)]
    losses = np.zeros(len(LAMBDAS))
    oof = np.full((len(LAMBDAS), len(table.y)), np.nan)
    if set(np.unique(table.qid[train]).tolist()) != set(train_q):
        raise ValueError("kernel training questions differ from the fitting partition's questions")
    for a, b in inner:
        if set(np.unique(table.qid[a]).tolist()) != set(train_q):
            raise ValueError("inner partition question set differs; kernel would need rebuilding")
        xa, xb, *_ = cqi_design(table, blocks, a, b, mode, K, train_q, rng_seed)
        for j, lam in enumerate(LAMBDAS):
            m = fit_weighted(xa, table.y[a], pw(table.pid[a]), lam)
            s = m.decision_function(xb)
            oof[j, b] = s
            losses[j] += wlogloss(table.y[b], s, pw(table.pid[b])) * len(np.unique(table.pid[b]))  # person-balanced
    best = int(np.argmax(-losses[::-1]))  # ties: stronger regularisation (larger lambda) preferred
    best = len(LAMBDAS) - 1 - best
    xa, xb, U, stats, raw = cqi_design(table, blocks, train, test, mode, K, train_q, rng_seed)
    m = fit_weighted(xa, table.y[train], pw(table.pid[train]), LAMBDAS[best])
    return dict(test=m.decision_function(xb), oof=oof[best, train], lam=LAMBDAS[best], coef=m.coef_.ravel(),
                intercept=float(m.intercept_[0]), U=U, stats=stats, raw=raw)


def xtr_slices(fit):
    return fit["raw"][2]


def score_raw(fit, x_raw):
    return fit["intercept"] + project(x_raw, fit["U"]) @ fit["coef"]


# ----------------------------------------------------------------------------- W and bootstrap
def pair_index(table, rows):
    pairs = e11.Pairs(table.pid[rows], table.y[rows], table.duration[rows])
    return pairs


def person_credit(pairs, score):
    """credit and count per person (length n_people of the row set)."""
    s = score[:, None]
    credit, counts = pairs.totals(s, np.ones(len(score), bool))
    return credit[:, 0], counts


def w_draws(credit, counts, M):
    vals = np.divide(credit, counts, out=np.zeros_like(credit, dtype=float), where=counts > 0)
    ok = (counts > 0).astype(float)
    return (M @ (vals * ok)) / (M @ ok)


def w_from(credit, counts, mult):
    ok = (counts > 0)
    wts = mult * ok
    vals = np.divide(credit, counts, out=np.zeros_like(credit), where=counts > 0)
    return float(np.sum(vals * wts) / np.sum(wts)) if np.sum(wts) > 0 else np.nan


def multiplicities(table, rows, draws, seed):
    people = np.unique(table.pid[rows])
    fold_of = {p: table.fold[rows][table.pid[rows] == p][0] for p in people}
    rng = np.random.default_rng(seed)
    M = np.ones((draws + 1, len(people)))
    for f in range(5):
        idx = np.flatnonzero([fold_of[p] == f for p in people])
        for d in range(1, draws + 1):
            M[d, idx] = np.bincount(rng.integers(len(idx), size=len(idx)), minlength=len(idx))
    return M


def simultaneous_lower(points, boot, level=LEVEL):
    """Max-statistic simultaneous one-sided lower bounds. Any non-finite value or zero SE makes the family unevaluable (NaN)."""
    points, boot = np.asarray(points, float), np.asarray(boot, float)
    se = boot.std(axis=0, ddof=1) if boot.shape[0] > 1 else np.full(points.shape, np.nan)
    if not (np.isfinite(points).all() and np.isfinite(boot).all() and np.isfinite(se).all() and (se > SE_TOL).all()):
        return np.full(points.shape, np.nan), float("nan")
    crit = float(np.quantile(np.max((boot - points) / se, axis=1), level))
    return points - crit * se, crit


# ----------------------------------------------------------------------------- main experiment
def run(table, texts, jobs, out):
    t0 = time.time()
    splits = list(e10.fold_splits(table))
    all_q = list(QUESTIONS)
    K = kernel(texts, all_q)
    # 1. support gate (no outcome)
    support = {}
    for f, inner, (train, test) in splits:
        xtr, _, _ = prep(table, BLOCKS, train, test)
        _, st = displacement(xtr, table.pid[train], table.qid[train], table.y[train], K, all_q)
        support[f] = st
    pairs_rows = e11.Pairs(table.pid, table.y, table.duration)
    contributing = np.zeros(5)
    people = np.unique(table.pid)
    for i, p in enumerate(people):
        if i in pairs_rows.person:
            contributing[table.fold[table.pid == p][0]] += 1
    frac_people = (contributing / PILOT_PER_FOLD).tolist()
    frac_v = [min(s["pairs_v_pos"][a] / max(s["pairs"][a], 1) for a in (0, 1)) for s in support.values()]
    support_ok = all(x >= .8 for x in frac_people) and all(x >= .8 for x in frac_v)
    json.dump(dict(frac_people=frac_people, frac_v=frac_v, support=support, passes=support_ok),
              open(out / "support.json", "w"), indent=1)
    if not support_ok:
        return dict(stopped="support gate failed", frac_people=frac_people, frac_v=frac_v)

    # 2. fits
    check_deadline("fits")
    tasks = []
    for f, inner, (train, test) in splits:
        tasks.append((f, "cqi", dict(mode="real")))
        tasks.append((f, "U0", dict(mode="none")))
        tasks.append((f, "modalitywise", dict(mode="modalitywise")))
        tasks.append((f, "cqi_noA", dict(mode="real", blocks=("T", "V"))))
        tasks.append((f, "cqi_noV", dict(mode="real", blocks=("T", "A"))))
        tasks.append((f, "cqi_noT", dict(mode="real", blocks=("A", "V"))))  # descriptive: text beyond A+V (independent review)
        for j in range(N_SHAM):
            tasks.append((f, f"sham{j}", dict(mode="sham", rng_seed=CONTROL_SEED + 1000 * j)))  # one ordering per (sham, person), shared across folds
        for j in range(N_PERM):
            perm = np.arange(25)
            perm[4:] = 4 + np.random.default_rng(CONTROL_SEED + 50000 + j).permutation(21)
            tasks.append((f, f"kperm{j}", dict(mode="real", perm=perm)))
        for j in range(N_RAND):
            tasks.append((f, f"rand{j}", dict(mode="random", rng_seed=CONTROL_SEED + 90000 + 1000 * j + f)))

    def one(f, name, kw):
        _, inner, (train, test) = splits[f]
        return f, name, fit_cqi(table, train, test, inner, K=K, train_q=all_q, **kw)

    fits = Parallel(n_jobs=jobs)(delayed(one)(f, n, kw) for f, n, kw in tasks)
    fit = {(f, n): r for f, n, r in fits}
    ref_arms = {"R1": ("N", "T_b"), "R2": ("N", "T_b", "A"), "R3": ("N", "T_b", "A", "V"),
                "T": ("T_b",), "A": ("A",), "V": ("V",), "N": ("N",), "D": ("D",)}
    rfits = Parallel(n_jobs=jobs)(delayed(lambda f, n: (f, n, e10.fit_arm_fold(table, ref_arms[n], splits[f][1], splits[f][2])))(f, n)
                                  for f in range(5) for n in ref_arms)
    rfit = {(f, n): r for f, n, r in rfits}

    n = len(table.y)
    scores = {}
    names = sorted({k[1] for k in fit} | set(ref_arms) | {"R4", "R5"})
    for name in names:
        scores[name] = np.full(n, np.nan)
    for f, inner, (train, test) in splits:
        for (ff, name), r in fit.items():
            if ff == f:
                scores[name][test] = r["test"]
        for name in ref_arms:
            scores[name][test] = rfit[(f, name)][0]
        tl, to = rfit[(f, "T")][0], rfit[(f, "T")][1]
        al, ao = rfit[(f, "A")][0], rfit[(f, "A")][1]
        scores["R4"][test] = tl / max(to.std(), 1e-6) + al / max(ao.std(), 1e-6)
        scores["R5"][test] = fit[(f, "U0")]["test"]

    # 3. W and bootstrap
    check_deadline("bootstrap")
    pairs = e11.Pairs(table.pid, table.y, table.duration)
    M = multiplicities(table, np.arange(n), BOOT, BOOT_SEED)
    pid_people = np.unique(table.pid)
    pos_people = np.array(pairs.person)

    def wdraws(score):
        credit, counts = person_credit(pairs, score)
        return w_draws(credit, counts, M)

    W = {name: wdraws(scores[name]) for name in names}
    sham_names = [f"sham{j}" for j in range(N_SHAM)]
    sham_med = np.median(np.stack([W[s] for s in sham_names]), axis=0)
    kperm_med = np.median(np.stack([W[f"kperm{j}"] for j in range(N_PERM)]), axis=0)
    rand_med = np.median(np.stack([W[f"rand{j}"] for j in range(N_RAND)]), axis=0)

    def family(diffs):
        pts = np.array([d[0] for d in diffs])
        boot = np.stack([d[1:] for d in diffs], axis=1)
        low, crit = simultaneous_lower(pts, boot)
        return pts, low, crit

    prim = ["R1", "R2", "R3", "R4", "R5"]
    pp, pl, pc = family([W["cqi"] - W[r] for r in prim])

    # held-out replication of the displacement (evaluator only)
    rep_person = np.zeros(len(pid_people))
    rep_class = np.zeros((2, len(pid_people)))
    has = np.zeros(len(pid_people), bool)
    diag = {}
    for f, inner, (train, test) in splits:
        r = fit[(f, "cqi")]
        xtr, xte, _ = r["raw"]
        Btr, _ = displacement(xtr, table.pid[train], table.qid[train], table.y[train], K, all_q)
        u0 = fit[(f, "U0")]["coef"]
        diag[f] = dict(singular_values=np.linalg.svd(Btr, compute_uv=False).tolist(),
                       R5_coef_share_in_removed_span=float(np.linalg.norm(r["U"].T @ u0) / max(np.linalg.norm(u0), 1e-300)),
                       modality_norms={b: np.linalg.norm(Btr[sl], axis=0).tolist() for b, sl in xtr_slices(r).items()})
        mom = person_moment(xte, table.pid[test], table.qid[test], table.y[test], K, all_q)
        for p, (m0, m1) in mom.items():
            i = int(np.searchsorted(pid_people, p))
            v = 0.0
            for a, mm in ((0, m0), (1, m1)):
                if mm is not None:
                    v += Btr[:, a] @ mm
                    rep_class[a, i] = Btr[:, a] @ mm
            rep_person[i] = v
            has[i] = True
    rep_draws = np.array([np.sum(M[d] * rep_person * has) / np.sum(M[d] * has) for d in range(BOOT + 1)])
    mp, ml, mc = family([rep_draws, W["cqi"] - sham_med])
    rep_class_point = [float(np.sum(rep_class[a] * has) / np.sum(has)) for a in (0, 1)]

    # 4. attribution: refits and test-time donor replacement (CQI vs U0 advantage)
    check_deadline("attribution")
    ap, al_, ac = family([W["cqi"] - W["cqi_noA"], W["cqi"] - W["cqi_noV"]])
    donor, donor_detail = donor_losses(table, splits, fit, pairs, M)
    dp, dl, dc = family([donor[k] for k in sorted(donor) if not k.endswith("coverage")]) if donor else (None, None, None)

    # 5. shortcuts, calibration, double withholding, assignment shuffle
    check_deadline("shortcuts")
    brier = brier_family(table, splits, fit, rfit, prim, M)
    double = double_withheld(table, texts, jobs)
    check_deadline("double withholding")
    shuffle = assignment_shuffle(table, texts, splits, jobs)

    check_deadline("gates")
    gates = {
        "prediction": bool(all(pp >= .010) and all(pl > 0)),
        "mechanism_replication": bool(ml[0] > 0),
        "mechanism_sham": bool(mp[1] >= .005 and ml[1] > 0),
        "attribution_refit": bool(all(al_ > 0)),
        "attribution_donor": bool(donor and all(dl > 0) and all(v >= .7 for k, v in donor.items() if k.endswith("coverage"))),
        "shortcut_kperm": bool(W["cqi"][0] - kperm_med[0] > 0),
        "shortcut_random": bool(W["cqi"][0] - rand_med[0] > 0),
        "double_withheld": bool(double["cqi_minus_R1"] > 0 and double["cqi_minus_U0"] > 0),
        "brier": bool(brier["evaluable"] and all(u < .005 for u in brier["upper"])),
    }
    result = dict(
        protocol="19_CQI_P1", pilot_people=pid_people.tolist(), n_rows=int(n), support=dict(frac_people=frac_people, frac_v=frac_v),
        W={k: float(v[0]) for k, v in W.items() if not k.startswith(("sham", "kperm", "rand"))},
        W_sham=dict(median=float(sham_med[0]), values=[float(W[s][0]) for s in sham_names]),
        W_kperm_median=float(kperm_med[0]), W_rand_median=float(rand_med[0]),
        primary=dict(refs=prim, point=pp.tolist(), lower=pl.tolist(), critical=pc),
        mechanism=dict(names=["replication", "cqi_minus_sham_median"], point=mp.tolist(), lower=ml.tolist(), critical=mc),
        attribution_refit=dict(names=["minus_noA", "minus_noV"], point=ap.tolist(), lower=al_.tolist(), critical=ac),
        attribution_donor=dict(names=sorted(k for k in donor if not k.endswith("coverage")),
                               point=None if dp is None else dp.tolist(), lower=None if dl is None else dl.tolist(),
                               coverage={k: v for k, v in donor.items() if k.endswith("coverage")}),
        diagnostics=dict(per_fold=diag, replication_by_class=rep_class_point, donor_detail=donor_detail),
        brier=brier, double_withheld=double, assignment_shuffle=shuffle,
        lambdas={n_: [fit[(f, n_)]["lam"] for f in range(5)] for n_ in ("cqi", "U0", "cqi_noA", "cqi_noV", "cqi_noT", "modalitywise")},
        constraint_rank={f: int(fit[(f, "cqi")]["U"].shape[1]) for f in range(5)},
        gates=gates, verdict="PASS" if all(gates.values()) else "FAIL",
        seeds=dict(fit=FIT_SEED, control=CONTROL_SEED, boot=BOOT_SEED), boot=BOOT, level=LEVEL,
        elapsed_seconds=time.time() - t0)
    return result


def donor_losses(table, splits, fit, pairs, M):
    """Loss of the CQI-over-U0 advantage under test-time replacement of audio or video (49 label-blind maps each)."""
    rng = np.random.default_rng(CONTROL_SEED + 7)
    n = len(table.y)
    out = {}
    detail = {}
    for stream in ("A", "V"):
        for scheme in ("within", "cross"):
            adv_map = []
            eligible = np.zeros(n, bool)
            donors_by_row = {}
            for i in range(n):
                if scheme == "within":
                    cand = np.flatnonzero((table.pid == table.pid[i]) & (np.arange(n) != i))
                else:
                    cand = np.flatnonzero((table.qid == table.qid[i]) & (table.pid != table.pid[i]) & (table.fold == table.fold[i]))
                lo = np.minimum(table.duration[cand], table.duration[i])
                hi = np.maximum(table.duration[cand], table.duration[i])
                cand = cand[(lo > 0) & (hi <= 1.2 * lo)]
                if len(cand):
                    donors_by_row[i] = cand
                    eligible[i] = True
            cov = []
            for f in range(5):
                test = splits[f][2][1]
                cov.append(float(eligible[test].mean()))
            maps = [np.array([rng.choice(donors_by_row[i]) if eligible[i] else i for i in range(n)]) for _ in range(N_DONOR)]
            base = {}
            repl = {}
            for name in ("cqi", "U0"):
                s0 = np.full(n, np.nan)
                sr = np.full((N_DONOR, n), np.nan)
                for f in range(5):
                    test = splits[f][2][1]
                    r = fit[(f, name)]
                    xtr, xte, sl = r["raw"]
                    s0[test] = score_raw(r, xte)
                    # rebuild the test raw matrix with the stream swapped (donor's preprocessed coordinates)
                    pos = {row: k for k, row in enumerate(test)}
                    for mi, mp_ in enumerate(maps):
                        xs = xte.copy()
                        src = mp_[test]
                        ok = np.array([s in pos for s in src])
                        xs[np.ix_(ok, np.arange(xs.shape[1])[sl[stream]])] = xte[[pos[s] for s in src[ok]]][:, sl[stream]]
                        sr[mi, test] = score_raw(r, xs)
                base[name], repl[name] = s0, sr
            sup = eligible
            _, full_counts = person_credit_mask(pairs, np.zeros(n), np.ones(n, bool))
            _, sup_counts = person_credit_mask(pairs, np.zeros(n), sup)
            people_fold = np.array([table.fold[table.pid == p][0] for p in np.unique(table.pid)])
            pair_cov = [float(sup_counts[people_fold == f].sum() / max(full_counts[people_fold == f].sum(), 1))
                        for f in range(5)]
            out[f"{stream}_{scheme}_paircoverage"] = min(pair_cov)
            def wd(score):
                c, k = person_credit_mask(pairs, score, sup)
                return w_draws(c, k, M)
            wc, wu = wd(base["cqi"]), wd(base["U0"])
            rc = np.mean([wd(repl["cqi"][mi]) for mi in range(N_DONOR)], axis=0)
            ru = np.mean([wd(repl["U0"][mi]) for mi in range(N_DONOR)], axis=0)
            intact, repl_adv = wc - wu, rc - ru
            detail[f"{stream}_{scheme}"] = dict(cqi_intact=float(wc[0]), U0_intact=float(wu[0]),
                                                cqi_replaced=float(rc[0]), U0_replaced=float(ru[0]))
            if not (np.isfinite(intact).all() and np.isfinite(repl_adv).all()):
                raise ValueError(f"donor W not finite for {stream}_{scheme} (unsupported draw)")
            out[f"{stream}_{scheme}"] = intact - repl_adv
            out[f"{stream}_{scheme}_coverage"] = min(cov)
    return out, detail


def person_credit_mask(pairs, score, support):
    credit, counts = pairs.totals(score[:, None], support)
    return credit[:, 0], counts


class CalibrationFailure(RuntimeError):
    pass


def brier_family(table, splits, fit, rfit, prim, M):
    """Brier on calibrated probabilities (positive-slope Platt on inner OOF scores); upper bounds of CQI - ref."""
    from scipy.optimize import minimize
    from scipy.special import expit
    n = len(table.y)
    probs = {}
    failures = []
    params = []
    def platt(oof, y, w):
        def obj(c):
            z = c[0] + c[1] * oof
            return np.sum(w * np.logaddexp(0, np.where(y == 1, -z, z)))
        r = minimize(obj, [0, 1], bounds=((None, None), (0, None)), method="L-BFGS-B")
        if not (r.success and np.isfinite(r.x).all() and np.isfinite(r.fun) and r.x[1] > 0):
            raise CalibrationFailure(f"success={r.success}, slope={r.x[1]}")
        return r.x
    for name in ("cqi", *prim):
        p = np.full(n, np.nan)
        for f, inner, (train, test) in splits:
            if name == "cqi" or name == "R5":
                r = fit[(f, "cqi" if name == "cqi" else "U0")]
                oof, te = r["oof"], r["test"]
            elif name == "R4":
                tl, to = rfit[(f, "T")][0], rfit[(f, "T")][1]
                al, ao = rfit[(f, "A")][0], rfit[(f, "A")][1]
                oof = to / max(to.std(), 1e-6) + ao / max(ao.std(), 1e-6)
                te = tl / max(to.std(), 1e-6) + al / max(ao.std(), 1e-6)
            else:
                te, oof = rfit[(f, name)][0], rfit[(f, name)][1]
            try:
                a, b = platt(oof, table.y[train], pw(table.pid[train]))
            except CalibrationFailure as e:
                failures.append(f"{name} fold {f}: {e}")
                continue
            params.append(dict(arm=name, fold=int(f), intercept=float(a), slope=float(b)))
            p[test] = expit(a + b * te)
        probs[name] = p
    people = np.unique(table.pid)
    idx = np.searchsorted(people, table.pid)
    def bdraws(p):
        sq = (p - table.y) ** 2
        per = np.bincount(idx, sq) / np.bincount(idx)
        return np.array([np.sum(M[d] * per) / np.sum(M[d]) for d in range(M.shape[0])])
    B = {k: bdraws(v) for k, v in probs.items()}
    diffs = [B["cqi"] - B[r] for r in prim]
    pts = np.array([d[0] for d in diffs])
    boot = np.stack([d[1:] for d in diffs], axis=1)
    neg_low, crit = simultaneous_lower(-pts, -boot)  # upper bound of (CQI - ref) = -lower bound of (ref - CQI)
    upper = -neg_low
    return dict(refs=prim, brier={k: float(v[0]) for k, v in B.items()}, point=pts.tolist(), upper=upper.tolist(),
                critical=crit, calibration_failures=failures, calibration=params, evaluable=bool(not failures and np.isfinite(upper).all()))


def double_withheld(table, texts, jobs):
    """Joint person-and-question withholding: train on other folds and qid%3 != g; score fold f, qid%3 == g."""
    cells = []
    for f in range(5):
        for g in range(3):
            train = np.flatnonzero((table.fold != f) & (table.qid % 3 != g))
            test = np.flatnonzero((table.fold == f) & (table.qid % 3 == g))
            tq = sorted(set(table.qid[train]))
            inner = [(train[a], train[b]) for a, b in e10.GroupKFold(3).split(train, groups=table.pid[train])]
            cells.append((f, g, train, test, tq, inner))

    def one(f, g, train, test, tq, inner):
        K = kernel(texts, tq)
        c = fit_cqi(table, train, test, inner, K=K, train_q=tq)
        u = fit_cqi(table, train, test, inner, mode="none", K=K, train_q=tq)
        r1 = e10.fit_arm_fold(table, ("N", "T_b"), inner, (train, test))[0]
        return f, g, test, c["test"], u["test"], r1

    res = Parallel(n_jobs=jobs)(delayed(one)(*c) for c in cells)
    n = len(table.y)
    totals = {k: [np.zeros(len(np.unique(table.pid))), np.zeros(len(np.unique(table.pid)))] for k in ("cqi", "U0", "R1")}
    people = np.unique(table.pid)
    for f, g, test, c, u, r1 in res:
        sub_pairs = e11.Pairs(table.pid[test], table.y[test], table.duration[test])
        sub_people = np.unique(table.pid[test])
        for k, s in (("cqi", c), ("U0", u), ("R1", r1)):
            cr, ct = person_credit(sub_pairs, s)
            ix = np.searchsorted(people, sub_people)
            totals[k][0][ix] += cr
            totals[k][1][ix] += ct
    W = {k: w_from(v[0], v[1], np.ones(len(people))) for k, v in totals.items()}
    return dict(W=W, cqi_minus_R1=W["cqi"] - W["R1"], cqi_minus_U0=W["cqi"] - W["U0"])


def assignment_shuffle(table, texts, splits, jobs):
    """Whole-pipeline within-person permutation of assignments among the 21 eligible answers (9 kept)."""
    K = kernel(texts, list(QUESTIONS))

    def one(j):
        rng = np.random.default_rng(CONTROL_SEED + 300000 + j)
        y = table.y.copy()
        for p in np.unique(table.pid):
            rows = np.flatnonzero(table.pid == p)
            y[rows] = rng.permutation(y[rows])
        t = replace(table, y=y)
        s = np.full(len(y), np.nan)
        for f, inner, (train, test) in splits:
            s[test] = fit_cqi(t, train, test, inner, K=K, train_q=list(QUESTIONS))["test"]
        pairs = e11.Pairs(t.pid, t.y, t.duration)
        c, k = person_credit(pairs, s)
        return w_from(c, k, np.ones(len(c)))

    vals = Parallel(n_jobs=jobs)(delayed(one)(j) for j in range(N_SHUFFLE))
    return dict(W=vals, mean=float(np.mean(vals)), max=float(np.max(vals)))


def main():
    ap = argparse.ArgumentParser()
    for a in ("table", "split", "text_dir", "labels", "questions", "out"):
        ap.add_argument(a, type=Path)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--preflight", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    if e10.SOLVER != "sklearn":
        raise ValueError("protocol 19 requires the CPU sklearn solver (unset E10_SOLVER)")
    table = load(a)
    texts = questions(a.questions)
    if a.preflight:
        K = kernel(texts, list(QUESTIONS))
        sub = K[4:, 4:]
        off = sub[~np.eye(21, dtype=bool)]
        json.dump(dict(rows=len(table.y), people=len(np.unique(table.pid)), per_fold=np.bincount(table.fold).tolist(),
                       K_offdiag_mean=float(off.mean()), K_offdiag_zero_fraction=float((off == 0).mean())),
                  open(a.out / "preflight.json", "w"), indent=1)
        return
    try:
        result = run(table, texts, a.jobs, a.out)
    except ResourceIndeterminate as e:
        result = dict(protocol="19_CQI_P1", verdict="RESOURCE-INDETERMINATE", reason=str(e))
    result["provenance"] = provenance(a)
    json.dump(result, open(a.out / "results_CQI_P1.json", "w"), indent=1, default=float)
    print(result.get("verdict", result.get("stopped")))


def provenance(a):
    import platform
    import scipy
    import sklearn
    here = Path(__file__).resolve().parent

    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    return dict(
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), host=platform.node(), cpu_count=os.cpu_count(),
        python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
        e10_solver=e10.SOLVER,
        threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        code_sha256={n: sha(here / n) for n in ("cqi_p1.py", "run_cqi_p1.py", "e10_text_acoustic.py", "e11_at_b1.py",
                                                "e9_audio_increment.py")},
        input_sha256={"split": sha(a.split), "questions": sha(a.questions)},
        table_bytes=os.path.getsize(a.table), jobs=a.jobs, out=str(a.out))


if __name__ == "__main__":
    main()
