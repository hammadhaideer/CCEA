"""Protocol 72 (PROTOCOL_P72_DIRECTIONS_AND_NULL.md): (A) six planted low-between-person-variance directions in audio, video and text,
(B) a sham-label negative control. Frozen P54 code and the P70 fold runner are imported unchanged; P70 is not edited.

Usage: p72_directions_null.py cell  TABLE SPLIT TEXT_DIR LABELS OUT K      K = 0..5, one planted cell -> OUT/cell<K>.json + draws_cell<K>.npz
       p72_directions_null.py sham  TABLE SPLIT TEXT_DIR LABELS OUT SEED   one sham-label refit      -> OUT/sham<SEED>.json + draws_sham<SEED>.npz
       p72_directions_null.py --analyse OUT                               pass rules over all finished files -> OUT/results_P72.json
       p72_directions_null.py --synthetic                                 outcome-free checks of direction, planting, sham labels and the rules
No per-answer file is written."""
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p54_ccea as P  # noqa: E402
import p70_sensitivity as Q  # noqa: E402

AMP = 0.35                                   # inherited from P70; no other amplitude is run
CELLS = (("A", 701), ("A", 702), ("V", 703), ("V", 704), ("T_b", 705), ("T_b", 706))
SHAM_SEEDS = tuple(range(7201, 7231))
CUTOFF_UTC = 1797652800.0                    # 2026-12-19 04:00 UTC = 12:00 Beijing
ARMS = Q.ARMS
REPRO = Q.REPRO


def direction(x, pid, seed):
    """Seeded random direction inside the bottom quarter (rounded up) of the non-null between-participant eigenmodes.
    Label-free; built from all development rows like the P70 direction."""
    x = x.astype(float)
    assert not np.isnan(x).all(0).any(), "a column of this block is entirely missing"
    med = np.nanmedian(x, 0)
    f = np.where(np.isnan(x), med, x)
    mu, sd = f.mean(0), f.std(0)
    keep = sd > 1e-12
    z = np.where(keep, (f - mu) / np.where(keep, sd, 1.0), 0.0)
    people, n = np.unique(pid, return_counts=True)
    assert (n == 21).all(), "expected 21 answers per participant"
    M = np.stack([z[pid == p].mean(0) for p in people]) * np.sqrt(n)[:, None]
    _, sv, Vt = np.linalg.svd(M, full_matrices=False)
    ev = sv ** 2
    nz = np.flatnonzero(ev > 1e-10 * ev[0])
    assert len(nz) >= 4, "too few non-null eigenmodes"
    k = math.ceil(len(nz) / 4)
    low = nz[np.argsort(ev[nz])[:k]]               # the k smallest non-null eigenvalues
    g = np.random.Generator(np.random.PCG64(seed)).normal(size=x.shape[1])
    u = Vt[low].T @ (Vt[low] @ g)
    assert np.linalg.norm(u) > 1e-8, "projected direction has zero norm"
    u = u / np.linalg.norm(u)
    u = u * np.sign(u[np.argmax(np.abs(u))])
    share = float(ev[low].sum() / ev[nz].sum())
    return u, z, keep, sd, n, dict(mu=mu, med=med, n_modes=int(k), n_nonnull=int(len(nz)), between_variance_share=share)


def plant(x, y, pid, a, seed):
    """Same planting as P70 (a * s * (y - 9/21) along u in raw units), with the P72 direction u."""
    u, z, keep, sd, n, info = direction(x, pid, seed)
    mu, med = info.pop("mu"), info.pop("med")
    s = np.sqrt((Q.within(z @ u, pid) ** 2).sum() / (n - 1).sum())
    people = np.unique(pid)
    assert np.allclose([y[pid == p].mean() for p in people], 9 / 21), "planting assumes 9 of 21 per person"
    d = a * s * (y - 9 / 21)
    xp = x.astype(float) + np.outer(d, np.where(keep, u * sd, 0.0))
    base = z @ u
    assert np.abs([d[pid == p].sum() for p in people]).max() < 1e-8, "person means of the signal must vanish"
    obs = ~np.isnan(x.astype(float))
    shift = 0.0
    for p in people:                                # observed-entry person means before and after planting, in column SDs
        r = pid == p
        o = obs[r].sum(0) > 0
        m0 = np.nanmean(x[r][:, o], 0)
        m1 = np.nanmean(xp[r][:, o], 0)
        shift = max(shift, float(np.max(np.abs(m1 - m0) / np.where(sd[o] > 1e-12, sd[o], 1.0))))
    info.update(max_mean_shift_sd=shift)
    fp = np.where(np.isnan(xp), med, xp)           # REF sees the planted matrix itself: no signal where an entry is missing
    proj = (np.where(keep, (fp - mu) / np.where(keep, sd, 1.0), 0.0)) @ u
    assert np.allclose(proj - base, d * ((obs * u ** 2 * keep).sum(1)), atol=1e-8), "REF projection must follow the observed entries"
    info.update(s=float(s))
    return xp, proj, info


def sham_labels(pid, seed):
    assert all((pid == p).sum() == 21 for p in np.unique(pid)), "expected 21 answers per participant"
    rng = np.random.Generator(np.random.PCG64(seed))
    y = np.zeros(len(pid), int)
    for p in np.unique(pid):
        idx = np.flatnonzero(pid == p)
        y[rng.choice(idx, 9, replace=False)] = 1
    return y


def run_null(t, e10):
    """C2 and CCEA only (the P70 runner without STACK, noW and REF)."""
    n = len(t.y)
    S, INFO = {}, {}
    for f, inner, (tr, te) in e10.fold_splits(t):
        t0 = time.time()
        z2, oof2, c2 = e10.fit_arm_fold(t, P.ALLB, inner, (tr, te))
        sp = {m: e10.fit_arm_fold(t, P.SPEC[m], inner, (tr, te)) for m in P.MODS}
        sel, info = P.select_fold(t, e10, inner, tr, te, {"C2": c2, **{m: sp[m][2] for m in P.MODS}})
        R = P.Resid(t, e10, tr, te, (oof2, z2), {m: (sp[m][1], sp[m][0]) for m in P.MODS})
        C, kw = sel["CCEA"]
        xa, xb = R.X(C, **kw)
        out = {"C2": z2, "CCEA": P.fit_offset(xa, t.y[tr], R.oa, xb, R.ob, C, "CCEA refit")}
        for k, v in out.items():
            assert v is not None, (k, "outer refit failed to converge")
            S.setdefault(k, np.full(n, np.nan))[te] = v
        info.update(C_outer=c2, seconds=time.time() - t0)
        INFO[str(f)] = info
        print("fold", f, "seconds", round(info["seconds"]), flush=True)
    assert all(np.isfinite(v).all() for v in S.values())
    return S, INFO


def _upper95(K, m):
    from scipy.stats import beta
    return 1.0 if K >= m else float(beta.ppf(.95, K + 1, m - K))


def ci(v):
    return [float(np.quantile(v[1:], .025)), float(np.quantile(v[1:], .975))]


def analyse(out):
    out = Path(out)
    cells = [k for k in range(len(CELLS)) if (out / f"draws_cell{k}.npz").exists() and (out / f"cell{k}.json").exists()]
    res = dict(protocol="72_DIRECTIONS_AND_NULL", cells_finished=cells, cells_planned=len(CELLS))
    if cells:
        D = {k: np.load(out / f"draws_cell{k}.npz") for k in cells}
        G = {k: D[k]["REF"] - D[k]["C2"] for k in cells}
        d = {k: D[k]["CCEA"] - D[k]["C2"] for k in cells}
        T = np.stack([d[k] for k in cells] + [d[k] - G[k] / 2 for k in cells])
        half = float(np.quantile(np.abs(T[:, 1:] - T[:, :1]).max(0), .95))
        rows, qual, passed = [], [], []
        for k in cells:
            r = dict(cell=k, block=CELLS[k][0], seed=CELLS[k][1], G=float(G[k][0]), G_ci=ci(G[k]), D=float(d[k][0]), D_ci=ci(d[k]),
                     vs_noW=float(D[k]["CCEA"][0] - D[k]["CCEA-noW"][0]), vs_STACK=float(D[k]["CCEA"][0] - D[k]["STACK"][0]),
                     W={a: float(D[k][a][0]) for a in ARMS},
                     D_sim_low=float(d[k][0] - half), H_sim_low=float(d[k][0] - G[k][0] / 2 - half))
            r["qualifies"] = bool(.01 <= r["G"] <= .03 and r["G_ci"][0] > 0)
            r["passes"] = bool(r["qualifies"] and r["D_sim_low"] > 0 and r["H_sim_low"] >= 0)
            qual += [k] * r["qualifies"]
            passed += [k] * r["passes"]
            rows.append(r)
        res.update(sim_half_width=half, rows=rows, qualified=qual, passed=passed,
                   broad_recovery=bool(len(cells) == len(CELLS) and len(qual) == len(CELLS) and len(passed) == len(CELLS)))
    sh = [s for s in SHAM_SEEDS if (out / f"draws_sham{s}.npz").exists() and (out / f"sham{s}.json").exists()]
    assert sh == list(SHAM_SEEDS[:len(sh)]), "finished sham runs must be the first seeds in order"
    assert not list(out.glob("sham*.json")) or len(list(out.glob("sham*.json"))) == len(sh), "unvalidated sham files present" 
    if sh:
        rows = []
        for s in sh:
            z = np.load(out / f"draws_sham{s}.npz")
            dd = z["CCEA"] - z["C2"]
            lo = ci(dd)[0]
            rows.append(dict(seed=s, D=float(dd[0]), D_ci=ci(dd), positive=bool(lo > 0), gate=bool(lo > 0 and dd[0] >= .01)))
        m, K = len(rows), sum(r["positive"] for r in rows)
        res["sham"] = dict(completed=m, planned=len(SHAM_SEEDS), K=K, K_gate=sum(r["gate"] for r in rows), rows=rows,
                           flag_excess=bool(m == len(SHAM_SEEDS) and K >= 3), upper95=_upper95(K, m))
    k = 0
    while (out / f"results_P72_{k}.json").exists():
        k += 1
    with open(out / f"results_P72_{k}.json", "x") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "sham"}, indent=1)[:3000])
    if sh:
        print({k: v for k, v in res["sham"].items() if k != "rows"})
    return res


def synthetic():
    import tempfile
    rng = np.random.default_rng(0)
    pid = np.repeat(np.arange(40), 21)
    y = np.concatenate([rng.permutation(np.r_[np.ones(9), np.zeros(12)]) for _ in range(40)]).astype(int)
    x = rng.normal(size=(840, 30)) + np.repeat(rng.normal(size=(40, 30)) * 2, 21, 0)
    x[0, 3] = np.nan
    u, z, keep, sd, n, info = direction(x, pid, 701)
    assert np.isclose(np.linalg.norm(u), 1) and info["n_modes"] == math.ceil(info["n_nonnull"] / 4)
    assert info["between_variance_share"] < 0.25, info          # genuinely low-between-person-variance
    u2 = direction(x, pid, 701)[0]
    assert np.array_equal(u, u2), "seeded direction must be reproducible"
    assert abs(u @ direction(x, pid, 702)[0]) < .95
    xp, proj, inf2 = plant(x, y, pid, 0.35, 701)
    assert np.isnan(xp[0, 3]) and not np.isnan(xp[1, 3]), "missing entries must stay missing"
    xp0, _, _ = plant(x, y, pid, 0.0, 701)
    assert np.array_equal(np.nan_to_num(xp0), np.nan_to_num(x))
    for p in range(3):
        r = pid == p
        a_, b_ = np.nanmean(x[r], 0), np.nanmean(xp[r], 0)
        assert np.allclose(a_, b_, atol=0.35 * 3), "person means should stay close (imputed cell excepted)"
    ys = sham_labels(pid, 7201)
    assert all(ys[pid == p].sum() == 9 for p in range(40)) and not np.array_equal(ys, y)
    assert np.array_equal(ys, sham_labels(pid, 7201))
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(6):
            base = rng.normal(0, .001, 2001) + .62
            np.savez(Path(tmp) / f"draws_cell{k}.npz", C2=base, REF=base + .02, CCEA=base + .018, STACK=base, **{"CCEA-noW": base})
            (Path(tmp) / f"cell{k}.json").write_text("{}")
        r = analyse(tmp)
        assert r["passed"] == list(range(6)) and r["broad_recovery"]
        for s in SHAM_SEEDS[:5]:
            base = rng.normal(0, .001, 2001) + .62
            np.savez(Path(tmp) / f"draws_sham{s}.npz", C2=base, CCEA=base + rng.normal(0, .0002))
            (Path(tmp) / f"sham{s}.json").write_text("{}")
        r = analyse(tmp)
        assert r["sham"]["completed"] == 5 and not r["sham"]["flag_excess"]
    print("P72_SYNTHETIC_OK")


def main():
    if sys.argv[1:] == ["--synthetic"]:
        return synthetic()
    if sys.argv[1] == "--analyse":
        return analyse(sys.argv[2])
    import cerm_p1 as R
    import cqi_p1 as cq
    import e10_text_acoustic as e10
    import e11_at_b1 as e11
    mode, table, split, text_dir, labels, out, idx = sys.argv[1:8]
    assert mode in ("cell", "sham"), mode
    idx = int(idx)
    assert (0 <= idx < len(CELLS)) if mode == "cell" else idx in SHAM_SEEDS, idx
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    name = f"cell{idx}" if mode == "cell" else f"sham{idx}"
    assert not (out / f"{name}.json").exists() and not (out / f"draws_{name}.npz").exists(), f"{name} already run"
    with open(out / f"{name}.lock", "x"):            # exclusive start marker; a second launch of the same run fails here
        pass
    if mode == "sham":
        assert idx == SHAM_SEEDS[0] or (out / f"sham{idx - 1}.lock").exists(), "sham runs start in seed order"
        assert time.time() < CUTOFF_UTC, "past the pre-registered cutoff (19 Dec 2026 12:00 Beijing)"
    ref = json.load(open(Path(sys.argv[8]) if len(sys.argv) > 8 else "P70_RESULTS_20261215/a0.json"))
    assert ref.get("a") == 0.0 and ref["fold_info"], "reference must be the P70 a = 0 run"
    rep = ref["W"]
    assert all(abs(rep[k] - v) < 5e-7 for k, v in REPRO.items()), ("P70 a = 0 reference does not reproduce P54", rep)
    t = R.load(SimpleNamespace(table=Path(table), split=Path(split), text_dir=Path(text_dir), labels=Path(labels)))
    meta = dict(mode=mode, idx=idx)
    if mode == "cell":
        block, seed = CELLS[idx]
        xp, proj, info = plant(t.features[block], t.y, t.pid, AMP, seed)
        t.features[block] = xp
        meta.update(block=block, seed=seed, **info)
        S, INFO = Q.run(t, e10, proj)
    else:
        assert idx in SHAM_SEEDS
        t = dataclasses.replace(t, y=sham_labels(t.pid, idx))
        S, INFO = run_null(t, e10)
    pairs = e11.Pairs(t.pid, t.y, t.duration)
    M = cq.multiplicities(t, np.arange(len(t.y)), P.BOOT, P.BSEED)
    D = {k: cq.w_draws(*cq.person_credit(pairs, s), M) for k, s in S.items()}
    np.savez(out / f"tmp_{name}.npz", **D)
    os.replace(out / f"tmp_{name}.npz", out / f"draws_{name}.npz")
    W = {k: float(v[0]) for k, v in D.items()}
    json.dump(dict(meta=meta, W=W, fold_info=INFO, convergence_failures=P.FAILS), open(out / f"{name}.json", "w"), indent=1, default=float)
    print(name.upper(), meta, {k: round(v, 6) for k, v in W.items()}, flush=True)


if __name__ == "__main__":
    main()
