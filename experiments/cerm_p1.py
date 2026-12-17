"""CERM-P1 (protocol 20): Conditional Evidence-Routed Mixture of Experts on cached MDPE development features.
Usage: cerm_p1.py TABLE.npz SPLIT.csv TEXT_DIR LABELS_DIR OUT_DIR [--jobs N]
Development allow-list only (E11 loaders); reserve never opened. Run through run_cerm_p1.py (joblib pickling)."""
import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cqi_p1 as cq  # noqa: E402  (prep, pw, bootstrap, simultaneous bounds, deadline)
import e10_text_acoustic as e10  # noqa: E402
import e11_at_b1 as e11  # noqa: E402

QUESTIONS = np.arange(4, 25)
LAM_RES = (1e-3, 1e-2, 1e-1, 1.0)
RHO, B0 = 0.01, -2.0
STARTS = (-2.0, 0.0, 2.0)
N_PERM_GATE, N_PERM_MOD = 49, 19
FIT_SEED, CONTROL_SEED, BOOT_SEED = 20261125, 20261129, 20261128
BOOT = 10000
MODS = ("A", "V")


# ----------------------------------------------------------------------------- data
def load(args):
    table = e11.read_table(args.table, args.split, args.text_dir)
    with np.load(args.table, allow_pickle=False) as z:
        sel = np.isin(z["qid"].astype(int), QUESTIONS)
        if not np.array_equal(z["pid"][sel].astype(int), table.pid) or not np.array_equal(z["qid"][sel].astype(int), table.qid):
            raise ValueError("ViT rows do not align with the loaded table")
        vit = z["VG_VIT"][sel].astype(float)
    feats = dict(table.features)
    feats["V"] = vit
    table = e11.read_labels(replace(table, features=feats), args.labels)
    if len(np.unique(table.pid)) != 153 or len(table.y) != 153 * 21:
        raise ValueError("expected the 153-person development grid")
    return table


def raw_missing(table, m):
    x = table.features[m]
    return (~np.isfinite(x)).mean(axis=1)


# ----------------------------------------------------------------------------- experts
def fit_offset(z, y, off, w, lam):
    """Person-balanced L2 logistic regression with a fixed offset; returns (c, beta)."""
    d = z.shape[1]
    sgn = np.where(y == 1, 1.0, -1.0)

    def obj(p):
        c, b = p[0], p[1:]
        s = off + c + z @ b
        loss = np.sum(w * np.logaddexp(0, -sgn * s)) + 0.5 * lam * b @ b
        g = w * (expit(s) - y)
        return loss, np.concatenate(([g.sum()], z.T @ g + lam * b))
    r = minimize(obj, np.zeros(d + 1), jac=True, method="L-BFGS-B", options=dict(maxiter=10000, gtol=1e-9, ftol=1e-14))
    if not (np.isfinite(r.x).all() and (r.success or np.abs(obj(r.x)[1]).max() < 1e-6)):
        raise ValueError(f"offset logistic failed: {r.message}")
    return r.x[0], r.x[1:]


def residual_expert(table, m, train, test, off_train):
    """Delta_m conditional on text; lambda by grouped 3-fold inner CV (offsets fixed); returns Delta on test and lambda."""
    pid = table.pid
    losses = np.zeros(len(LAM_RES))
    pos = {r: i for i, r in enumerate(train)}
    for a, b in GroupKFold(3).split(train, groups=pid[train]):
        ra, rb = train[a], train[b]
        za, zb, _ = cq.prep(table, (m,), ra, rb)
        for j, lam in enumerate(LAM_RES):
            c, beta = fit_offset(za, table.y[ra], off_train[a], cq.pw(pid[ra]), lam)
            s = off_train[b] + c + zb @ beta
            losses[j] += cq.wlogloss(table.y[rb], s, cq.pw(pid[rb])) * len(np.unique(pid[rb]))
    best = len(LAM_RES) - 1 - int(np.argmin(losses[::-1]))  # ties: larger lambda
    ztr, zte, _ = cq.prep(table, (m,), train, test)
    c, beta = fit_offset(ztr, table.y[train], off_train, cq.pw(pid[train]), LAM_RES[best])
    return c + zte @ beta, np.linalg.norm(zte, axis=1), LAM_RES[best]


def inner_groups(table, rows):
    return [(rows[a], rows[b]) for a, b in GroupKFold(3).split(rows, groups=table.pid[rows])]


def text_unit(table, train, test, inner):
    """Reference expert s_T: test scores and out-of-fold training scores (E10 ridge on N+T)."""
    s_te, s_oof, _ = e10.fit_arm_fold(table, ("N", "T_b"), inner, (train, test))
    return s_te, s_oof


def modality_unit(table, train, test, inner, sT_oof_train):
    out = {}
    for m in MODS:
        d, q, lam = residual_expert(table, m, train, test, sT_oof_train)
        out[f"D_{m}"], out[f"q_{m}"], out[f"lam_{m}"] = d, q, lam
        out[f"s_{m}"] = e10.fit_arm_fold(table, (m,), inner, (train, test))[0]
    return out


# ----------------------------------------------------------------------------- router / combiners
def standardise(train_e, apply_e):
    mu, sd = train_e.mean(0), train_e.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (train_e - mu) / sd, (apply_e - mu) / sd


def evidence(sT, D, q, u):
    """e_m for m in A,V: [|D_m|, |s_T|, D_m s_T, |D_A - D_V|, q_m, u_m] -> array (n, 2, 6)."""
    gap = np.abs(D[:, 0] - D[:, 1])
    return np.stack([np.column_stack((np.abs(D[:, k]), np.abs(sT), D[:, k] * sT, gap, q[:, k], u[:, k])) for k in range(2)], 1)


def nuisance_evidence(table, rows):
    ld = np.log(np.maximum(table.duration[rows], 1e-3))
    base = np.column_stack((ld, table.chars[rows], table.order[rows]))
    e = np.column_stack((base, base ** 2))
    return np.stack([e, e], 1)


def fit_gate(y, w, base, S, E, mode, fixed_slopes_zero=False):
    """mode 'cerm': s = a + base + sum_m sig(g_m) S_m ;  mode 'moe': s = a + sum_k softmax([0, g_A, g_V])_k S_k (S has 3 cols, base unused).
    g_m = b_m0 + b_m'E_m. Penalty RHO*sum(||b_m||^2 + (b_m0 - B0)^2). Returns params."""
    k = E.shape[2]
    sgn = np.where(y == 1, 1.0, -1.0)

    def unpack(p):
        a = p[0]
        b0 = p[1:3]
        b = p[3:].reshape(2, k) if not fixed_slopes_zero else np.zeros((2, k))
        return a, b0, b

    def forward(p):
        a, b0, b = unpack(p)
        g = b0[None, :] + np.einsum("nmk,mk->nm", E, b)
        if mode == "cerm":
            pi = expit(g)
            s = a + base + np.sum(pi * S, 1)
            return s, g, pi
        logits = np.column_stack((np.zeros(len(g)), g))
        logits -= logits.max(1, keepdims=True)
        p_ = np.exp(logits)
        p_ /= p_.sum(1, keepdims=True)
        s = a + np.sum(p_ * S, 1)
        return s, g, p_

    def obj(p):
        a, b0, b = unpack(p)
        s, g, pi = forward(p)
        loss = np.sum(w * np.logaddexp(0, -sgn * s)) + RHO * (np.sum(b ** 2) + np.sum((b0 - B0) ** 2))
        r = w * (expit(s) - y)
        if mode == "cerm":
            dg = r[:, None] * S * pi * (1 - pi)
        else:
            dg = r[:, None] * pi[:, 1:] * (S[:, 1:] - (s - a)[:, None])
        grad_a = r.sum()
        grad_b0 = dg.sum(0) + 2 * RHO * (b0 - B0)
        grad_b = np.einsum("nm,nmk->mk", dg, E) + 2 * RHO * b
        gr = np.concatenate(([grad_a], grad_b0) + (() if fixed_slopes_zero else (grad_b.ravel(),)))
        return loss, gr

    best = None
    for st in STARTS:
        p0 = np.concatenate(([0.0], [st, st]) + (() if fixed_slopes_zero else (np.zeros(2 * k),)))
        r = minimize(obj, p0, jac=True, method="L-BFGS-B", options=dict(maxiter=5000, gtol=1e-8))
        ok = np.isfinite(r.fun) and np.isfinite(r.x).all() and (r.success or np.abs(r.jac).max() < 1e-5)
        if ok and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        raise ValueError(f"gate fit failed for mode {mode}")
    return dict(p=best.x, mode=mode, zero=fixed_slopes_zero, k=k, forward=None)


def gate_apply(fit, base, S, E):
    p, k = fit["p"], fit["k"]
    a, b0 = p[0], p[1:3]
    b = np.zeros((2, k)) if fit["zero"] else p[3:].reshape(2, k)
    g = b0[None, :] + np.einsum("nmk,mk->nm", E, b)
    if fit["mode"] == "cerm":
        pi = expit(g)
        return a + base + np.sum(pi * S, 1), pi
    logits = np.column_stack((np.zeros(len(g)), g))
    logits -= logits.max(1, keepdims=True)
    pr = np.exp(logits)
    pr /= pr.sum(1, keepdims=True)
    return a + np.sum(pr * S, 1), pr


def fit_stack(y, w, X, lam=1e-4):
    c, b = fit_offset(X, y, np.zeros(len(y)), w, lam)
    return c, b


# ----------------------------------------------------------------------------- one outer fold
def combine_fold(table, train, test, levA, levB, u_all):
    """Router-level fits on level-A (train rows) and application to level-B (test rows). Returns test scores per arm and probes."""
    y, pid = table.y, table.pid
    w = cq.pw(pid[train])
    sT_a, sT_b = levA["s_T"], levB["s_T"]
    D_a = np.column_stack([levA[f"D_{m}"] for m in MODS])
    D_b = np.column_stack([levB[f"D_{m}"] for m in MODS])
    q_a = np.column_stack([levA[f"q_{m}"] for m in MODS])
    q_b = np.column_stack([levB[f"q_{m}"] for m in MODS])
    u_a, u_b = u_all[train], u_all[test]
    S_a = np.column_stack([sT_a] + [levA[f"s_{m}"] for m in MODS])
    S_b = np.column_stack([sT_b] + [levB[f"s_{m}"] for m in MODS])
    ytr = y[train]
    out, probes = {}, {}

    Ea, Eb = evidence(sT_a, D_a, q_a, u_a), evidence(sT_b, D_b, q_b, u_b)
    Ea_s, Eb_s = np.empty_like(Ea), np.empty_like(Eb)
    for k in range(2):
        Ea_s[:, k], Eb_s[:, k] = standardise(Ea[:, k], Eb[:, k])
    g = fit_gate(ytr, w, sT_a, D_a, Ea_s, "cerm")
    out["CERM"], pi = gate_apply(g, sT_b, D_b, Eb_s)
    probes["pi"] = pi
    probes["router_params"] = g["p"].tolist()

    g1 = fit_gate(ytr, w, sT_a, D_a, Ea_s, "cerm", fixed_slopes_zero=True)
    out["K1_const_gate"], _ = gate_apply(g1, sT_b, D_b, Eb_s)
    probes["const_gate"] = expit(g1["p"][1:3]).tolist()

    Na, Nb = nuisance_evidence(table, train), nuisance_evidence(table, test)
    for k in range(2):
        Na[:, k], Nb[:, k] = standardise(Na[:, k], Nb[:, k])
    g3 = fit_gate(ytr, w, sT_a, D_a, Na, "cerm")
    out["K3_nuisance_router"], _ = gate_apply(g3, sT_b, D_b, Nb)

    gapS_a, gapS_b = np.abs(S_a[:, 1] - S_a[:, 2]), np.abs(S_b[:, 1] - S_b[:, 2])
    def moe_e(S, gap, q, u):
        return np.stack([np.column_stack((np.abs(S[:, 1 + k]), np.abs(S[:, 0]), S[:, 1 + k] * S[:, 0], gap, q[:, k], u[:, k]))
                         for k in range(2)], 1)
    Ma, Mb = moe_e(S_a, gapS_a, q_a, u_a), moe_e(S_b, gapS_b, q_b, u_b)
    for k in range(2):
        Ma[:, k], Mb[:, k] = standardise(Ma[:, k], Mb[:, k])
    gm = fit_gate(ytr, w, None, S_a, Ma, "moe")
    out["C4_MoE"], _ = gate_apply(gm, None, S_b, Mb)

    c, b = fit_stack(ytr, w, S_a)
    out["C3_calibrated_sum"] = c + S_b @ b
    out["C5_no_routing"] = sT_b + D_b.sum(1)
    out["T_plus_DA"] = sT_b + D_b[:, 0]
    out["T_plus_DV"] = sT_b + D_b[:, 1]
    return out, probes


def level_units(table, f, train, test, inner, text_cache=None):
    """Level A cells (3) and level B for one outer fold. text_cache reuses text scores (modality-permutation refits)."""
    cells = []
    for j, (a, b) in enumerate(inner):
        cells.append(("A", j, a, b, inner_groups(table, a)))
    cells.append(("B", 0, train, test, inner))
    res = {}
    for lev, j, tr, te, inn in cells:
        if text_cache is None:
            s_te, s_oof = text_unit(table, tr, te, inn)
        else:
            s_te, s_oof = text_cache[(lev, j)]
        mod = modality_unit(table, tr, te, inn, s_oof)
        res[(lev, j)] = dict(rows=te, s_T=s_te, s_oof=s_oof, **mod)
    return res


def assemble(table, train, res):
    """Stack the three level-A cells into train-row order."""
    levA = {}
    order = np.concatenate([res[("A", j)]["rows"] for j in range(3)])
    idx = np.argsort(order)
    if not np.array_equal(order[idx], np.sort(train)):
        raise ValueError("level-A cells do not partition the training rows")
    for key in res[("A", 0)]:
        if key in ("rows", "s_oof") or key.startswith("lam"):
            continue
        levA[key] = np.concatenate([res[("A", j)][key] for j in range(3)])[idx]
    return levA, res[("B", 0)]


# ----------------------------------------------------------------------------- evaluation helpers
def eta2(v, g):
    v = np.asarray(v, float)
    mu = v.mean()
    tot = np.sum((v - mu) ** 2)
    if tot <= 0:
        return 0.0
    between = sum(np.sum(g == k) * (v[g == k].mean() - mu) ** 2 for k in np.unique(g))
    return float(between / tot)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def run(table, jobs, out):
    t0 = time.time()
    splits = list(e10.fold_splits(table))
    n = len(table.y)
    u_all = np.column_stack([raw_missing(table, m) for m in MODS])

    # stage 1: experts (text + modality) per outer fold, parallel over (fold, cell)
    cq.check_deadline("experts")
    def unit(f, lev, j):
        _, inner, (train, test) = splits[f]
        if lev == "A":
            a, b = inner[j]
            tr, te, inn = a, b, inner_groups(table, a)
        else:
            tr, te, inn = train, test, inner
        s_te, s_oof = text_unit(table, tr, te, inn)
        mod = modality_unit(table, tr, te, inn, s_oof)
        return f, lev, j, dict(rows=te, s_T=s_te, s_oof=s_oof, **mod)
    cells = [(f, "A", j) for f in range(5) for j in range(3)] + [(f, "B", 0) for f in range(5)]
    got = Parallel(n_jobs=jobs)(delayed(unit)(*c) for c in cells)
    res = {f: {} for f in range(5)}
    for f, lev, j, r in got:
        res[f][(lev, j)] = r
    refs = Parallel(n_jobs=jobs)(delayed(lambda f, arm: (f, arm, e10.fit_arm_fold(table, arm, splits[f][1], splits[f][2])[0]))(f, arm)
                                 for f in range(5) for arm in (("N", "T_b", "A", "V"), ("T_b",)))

    # stage 2: routers and combiners
    cq.check_deadline("routers")
    scores = {}
    def put(name, rows, vals):
        scores.setdefault(name, np.full(n, np.nan))[rows] = vals
    pi_all = np.full((n, 2), np.nan)
    params, const_gate, lams = {}, {}, {}
    for f, inner, (train, test) in splits:
        levA, levB = assemble(table, train, res[f])
        o, pr = combine_fold(table, train, test, levA, levB, u_all)
        for k, v in o.items():
            put(k, test, v)
        put("C1_baichuan", test, levB["s_T"])
        pi_all[test] = pr["pi"]
        params[f], const_gate[f] = pr["router_params"], pr["const_gate"]
        lams[f] = {m: res[f][("B", 0)][f"lam_{m}"] for m in MODS}
    for f, arm, s in refs:
        put("C2_additive" if len(arm) == 4 else "T_only", splits[f][2][1], s)

    # stage 3: modality permutation refits (text cached; A and V rows permuted jointly within person)
    cq.check_deadline("modality permutations")
    text_cache = {f: {k: (v["s_T"], v["s_oof"]) for k, v in res[f].items()} for f in range(5)}
    def perm_refit(j):
        rng = np.random.default_rng(CONTROL_SEED + 1000 + j)
        src = np.arange(n)
        for p in np.unique(table.pid):
            rows = np.flatnonzero(table.pid == p)
            src[rows] = rng.permutation(rows)
        feats = dict(table.features)
        for m in MODS:
            feats[m] = table.features[m][src]
        t = replace(table, features=feats)
        u_p = u_all[src]
        s = np.full(n, np.nan)
        for f, inner, (train, test) in splits:
            r = level_units(t, f, train, test, inner, text_cache=text_cache[f])
            levA, levB = assemble(t, train, r)
            o, _ = combine_fold(t, train, test, levA, levB, u_p)
            s[test] = o["CERM"]
        return s
    perm_scores = Parallel(n_jobs=jobs)(delayed(perm_refit)(j) for j in range(N_PERM_MOD))

    # stage 4: W, bootstrap, gates
    cq.check_deadline("evaluation")
    for k, v in scores.items():
        if not np.isfinite(v).all():
            raise ValueError(f"arm {k} has missing scores")
    pairs = e11.Pairs(table.pid, table.y, table.duration)
    M = cq.multiplicities(table, np.arange(n), BOOT, BOOT_SEED)

    def wd(s):
        c, k = cq.person_credit(pairs, s)
        return cq.w_draws(c, k, M)
    W = {k: wd(v) for k, v in scores.items()}
    # K2: test-time within-person permutation of the gate (mean over 49)
    rng = np.random.default_rng(CONTROL_SEED + 7)
    k2 = []
    base = scores["C1_baichuan"]
    Dt = np.full((n, 2), np.nan)
    for f, inner, (train, test) in splits:
        _, levB = assemble(table, train, res[f])
        Dt[test] = np.column_stack([levB[f"D_{m}"] for m in MODS])
    intercept_free = scores["CERM"] - base - np.sum(pi_all * Dt, 1)  # router intercept a per fold
    for j in range(N_PERM_GATE):
        src = np.arange(n)
        for p in np.unique(table.pid):
            rows = np.flatnonzero(table.pid == p)
            src[rows] = rng.permutation(rows)
        k2.append(wd(base + intercept_free + np.sum(pi_all[src] * Dt, 1)))
    W["K2_perm_gate"] = np.mean(k2, axis=0)
    perm_W = np.stack([wd(s) for s in perm_scores])
    W["M1_modality_perm_median"] = np.median(perm_W, axis=0)

    def family(names):
        pts = np.array([W["CERM"][0] - W[k][0] for k in names])
        boot = np.stack([W["CERM"][1:] - W[k][1:] for k in names], 1)
        low, crit = cq.simultaneous_lower(pts, boot)
        return dict(refs=names, point=pts.tolist(), lower=low.tolist(), critical=crit)
    prim = family(["C1_baichuan", "C2_additive", "C3_calibrated_sum", "C4_MoE", "C5_no_routing"])
    route = family(["K1_const_gate", "K2_perm_gate"])
    modal = family(["M1_modality_perm_median"])
    gates = dict(
        prediction=bool(all(p >= .010 for p in prim["point"]) and all(l > 0 for l in prim["lower"])),
        routing_value=bool(all(p > 0 for p in route["point"]) and all(l > 0 for l in route["lower"])),
        modality=bool(modal["point"][0] >= .005 and modal["lower"][0] > 0),
        shortcut=bool(W["CERM"][0] - W["K3_nuisance_router"][0] > 0))

    # probes (test-time gates)
    probes = {}
    for k, m in enumerate(MODS):
        pc, pk = cq.person_credit(pairs, pi_all[:, k])
        probes[m] = dict(mean=float(pi_all[:, k].mean()), sd=float(pi_all[:, k].std()),
                         eta2_speaker=eta2(pi_all[:, k], table.pid), eta2_question=eta2(pi_all[:, k], table.qid),
                         within_person_auroc_vs_assignment=float(cq.w_from(pc, pk, np.ones(len(pc)))),
                         spearman_duration=spearman(pi_all[:, k], table.duration))
    flags, notes = [], []
    for m, pb in probes.items():
        if pb["eta2_speaker"] > .5:
            flags.append(f"{m}: speaker routing")
        if pb["eta2_question"] > .5:
            flags.append(f"{m}: question routing")
        if abs(pb["within_person_auroc_vs_assignment"] - .5) > .10:
            notes.append(f"{m}: preparation-correlated routing (diagnostic only; protocol 20 s.6)")
    all_pass = all(gates.values())
    if all_pass and not flags:
        decision = "GO"
    elif gates["routing_value"] and gates["modality"] and gates["shortcut"] and (
            (not gates["prediction"] and all(p > 0 for p in prim["point"])) or (gates["prediction"] and flags)):
        decision = "MODIFY"
    elif not gates["routing_value"] or not gates["modality"] or (
            W["CERM"][0] <= W["C5_no_routing"][0] and W["CERM"][0] <= W["K1_const_gate"][0]):
        decision = "REJECT"
    else:
        decision = "REJECT"  # remaining patterns (prediction fails with a non-positive point) do not meet MODIFY
    return dict(
        protocol="20_CERM_P1", n_people=int(len(np.unique(table.pid))), n_rows=int(n),
        W={k: float(v[0]) for k, v in W.items()}, W_modality_perm=[float(x) for x in perm_W[:, 0]],
        prediction=prim, routing=route, modality=modal,
        shortcut=dict(point=float(W["CERM"][0] - W["K3_nuisance_router"][0])),
        gates=gates, flags=flags, diagnostic_notes=notes, decision=decision, probes=probes,
        router_params=params, const_gate=const_gate, residual_lambdas=lams,
        seeds=dict(fit=FIT_SEED, control=CONTROL_SEED, boot=BOOT_SEED), boot=BOOT,
        elapsed_seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    for a in ("table", "split", "text_dir", "labels", "out"):
        ap.add_argument(a, type=Path)
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    if e10.SOLVER != "sklearn":
        raise ValueError("protocol 20 requires the CPU sklearn solver")
    table = load(a)
    try:
        result = run(table, a.jobs, a.out)
    except cq.ResourceIndeterminate as e:
        result = dict(protocol="20_CERM_P1", decision="RESOURCE-INDETERMINATE", reason=str(e))
    here = Path(__file__).resolve().parent
    result["provenance"] = dict(
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), cpu_count=os.cpu_count(),
        threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        code_sha256={n_: hashlib.sha256((here / n_).read_bytes()).hexdigest()
                     for n_ in ("cerm_p1.py", "run_cerm_p1.py", "cqi_p1.py", "e10_text_acoustic.py", "e11_at_b1.py")},
        split_sha256=hashlib.sha256(a.split.read_bytes()).hexdigest(), jobs=a.jobs)
    json.dump(result, open(a.out / "results_CERM_P1.json", "w"), indent=1, default=float)
    print(result.get("decision"))


if __name__ == "__main__":
    main()
