"""Protocol 70 (PROTOCOL_P70_SENSITIVITY.md): plant a known within-person audio signal and see whether CCEA recovers it.

Usage: p70_sensitivity.py TABLE SPLIT TEXT_DIR LABELS OUT A      one amplitude -> OUT/a<A>.json + draws_a<A>.npz
       p70_sensitivity.py --analyse OUT                          pass rule over all amplitudes
       p70_sensitivity.py --synthetic                            outcome-free check of planting and the pass rule
Frozen P54 code is imported unchanged. No per-answer file is written."""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p54_ccea as P  # noqa: E402

AMPS = (0.0, 0.15, 0.25, 0.35, 0.5)
ARMS = ("C2", "CCEA", "STACK", "CCEA-noW", "REF")
REPRO = {"C2": .620793, "CCEA": .619130}


def within(z, pid):
    out = z.copy()
    for p in np.unique(pid):
        out[pid == p] -= z[pid == p].mean()
    return out


def plant(x, y, pid, a):
    """Return planted audio (raw units) and each row's projection on u (standardised units)."""
    x = x.astype(float)
    med = np.nanmedian(x, 0)
    f = np.where(np.isnan(x), med, x)
    mu, sd = f.mean(0), f.std(0)
    keep = sd > 1e-12
    z = np.where(keep, (f - mu) / np.where(keep, sd, 1.0), 0.0)
    people, n = np.unique(pid, return_counts=True)
    M = np.stack([z[pid == p].mean(0) for p in people]) * np.sqrt(n)[:, None]
    u = np.linalg.svd(M, full_matrices=False)[2][0]
    u = u * np.sign(u[np.argmax(np.abs(u))])
    s = np.sqrt((within(z @ u, pid) ** 2).sum() / (n - 1).sum())
    share = np.array([y[pid == p].mean() for p in people])
    assert np.allclose(share, 9 / 21), "planting assumes 9 of 21 per person"
    d = a * s * (y - 9 / 21)
    xp = x + np.outer(d, np.where(keep, u * sd, 0.0))
    proj = z @ u + d
    assert np.allclose(within(proj, pid), proj - (z @ u - within(z @ u, pid)), atol=1e-8), "person means moved"
    return xp, proj


def run(t, e10, proj):
    n = len(t.y)
    S, INFO = {}, {}
    for f, inner, (tr, te) in e10.fold_splits(t):
        t0 = time.time()
        z2, oof2, c2 = e10.fit_arm_fold(t, P.ALLB, inner, (tr, te))
        sp = {m: e10.fit_arm_fold(t, P.SPEC[m], inner, (tr, te)) for m in P.MODS}
        sel, info = P.select_fold(t, e10, inner, tr, te, {"C2": c2, **{m: sp[m][2] for m in P.MODS}})
        R = P.Resid(t, e10, tr, te, (oof2, z2), {m: (sp[m][1], sp[m][0]) for m in P.MODS})

        def refit(name, C, kw):
            xa, xb = R.X(C, **kw)
            return P.fit_offset(xa, t.y[tr], R.oa, xb, R.ob, C, f"{name} refit")

        C, kw = sel["CCEA"]
        out = {"C2": z2, "CCEA": refit("CCEA", C, kw), "STACK": refit("STACK", *sel["STACK"]),
               "CCEA-noW": refit("CCEA-noW", C, {**kw, "use": tuple(u for u in kw["use"] if u != "W")})}
        w = within(proj, t.pid)
        w = (w / (w[tr].std() + 1e-12))[:, None]
        out["REF"] = P.fit_offset(w[tr], t.y[tr], oof2, w[te], z2, 0.1, "REF")
        for k, v in out.items():
            assert v is not None, (k, "outer refit failed to converge")
            S.setdefault(k, np.full(n, np.nan))[te] = v
        info.update(C_outer=c2, seconds=time.time() - t0)
        INFO[str(f)] = info
        print("fold", f, "seconds", round(info["seconds"]), flush=True)
    assert all(np.isfinite(v).all() for v in S.values())
    return S, INFO


def analyse(out):
    out = Path(out)
    D = {a: np.load(out / f"draws_a{a:g}.npz") for a in AMPS}
    pos = [a for a in AMPS if a > 0]
    G = {a: D[a]["REF"] - D[a]["C2"] for a in AMPS}
    d = {a: D[a]["CCEA"] - D[a]["C2"] for a in AMPS}
    T = np.stack([d[a] for a in pos] + [d[a] - G[a] / 2 for a in pos])
    half = np.quantile(np.abs(T[:, 1:] - T[:, :1]).max(0), .95)
    ci = lambda v: [float(np.quantile(v[1:], .025)), float(np.quantile(v[1:], .975))]  # noqa: E731
    rows, qualified, passed = [], [], []
    for a in AMPS:
        r = dict(a=a, G=float(G[a][0]), G_ci=ci(G[a]), D=float(d[a][0]), D_ci=ci(d[a]),
                 vs_noW=float(D[a]["CCEA"][0] - D[a]["CCEA-noW"][0]), vs_STACK=float(D[a]["CCEA"][0] - D[a]["STACK"][0]),
                 W={k: float(D[a][k][0]) for k in ARMS})
        if a > 0:
            r.update(D_sim_low=float(d[a][0] - half), H_sim_low=float(d[a][0] - G[a][0] / 2 - half))
            if .01 <= r["G"] <= .03 and r["G_ci"][0] > 0:
                qualified.append(a)
                if r["D_sim_low"] > 0 and r["H_sim_low"] >= 0:
                    passed.append(a)
        rows.append(r)
    verdict = "PASS" if passed else ("recovery not demonstrated" if qualified else "target gain not produced")
    res = dict(protocol="70_SENSITIVITY", verdict=verdict, qualified=qualified, passed=passed, sim_half_width=float(half), rows=rows)
    json.dump(res, open(out / "results_P70.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    return res


def synthetic():
    import tempfile
    rng = np.random.default_rng(0)
    pid = np.repeat(np.arange(30), 21)
    y = np.concatenate([rng.permutation(np.r_[np.ones(9), np.zeros(12)]) for _ in range(30)]).astype(int)
    x = rng.normal(size=(630, 8)) + np.repeat(rng.normal(size=(30, 8)) * 2, 21, 0)
    x[0, 3] = np.nan
    x0, p0 = plant(x, y, pid, 0.0)
    assert np.array_equal(np.nan_to_num(x0), np.nan_to_num(x)), "a = 0 must change nothing"
    _, p1 = plant(x, y, pid, .5)
    assert np.isclose(within(p1, pid)[y == 1].mean() > within(p0, pid)[y == 1].mean(), True)
    with tempfile.TemporaryDirectory() as tmp:  # pass rule on made-up draws
        for a in AMPS:
            base = rng.normal(0, .001, 2001) + .62
            np.savez(Path(tmp) / f"draws_a{a:g}.npz", C2=base, REF=base + (.02 if a == .25 else .1 * a), CCEA=base + (.018 if a == .25 else 0),
                     STACK=base, **{"CCEA-noW": base})
        assert analyse(tmp)["passed"] == [.25]
    print("P70_SYNTHETIC_OK")


def main():
    if sys.argv[1:] == ["--synthetic"]:
        return synthetic()
    if sys.argv[1] == "--analyse":
        return analyse(sys.argv[2])
    import cerm_p1 as R
    import cqi_p1 as cq
    import e10_text_acoustic as e10
    import e11_at_b1 as e11
    table, split, text_dir, labels, out, a = sys.argv[1:7]
    a = float(a)
    assert a in AMPS
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    assert not (out / f"a{a:g}.json").exists(), "amplitude already run"
    if a > 0:
        rep = json.load(open(out / "a0.json"))["W"]
        assert all(abs(rep[k] - v) < 5e-7 for k, v in REPRO.items()), ("a = 0 did not reproduce P54", rep)
    t = R.load(SimpleNamespace(table=Path(table), split=Path(split), text_dir=Path(text_dir), labels=Path(labels)))
    xp, proj = plant(t.features["A"], t.y, t.pid, a)
    if a > 0:
        t.features["A"] = xp
    S, INFO = run(t, e10, proj)
    pairs = e11.Pairs(t.pid, t.y, t.duration)
    M = cq.multiplicities(t, np.arange(len(t.y)), P.BOOT, P.BSEED)
    D = {k: cq.w_draws(*cq.person_credit(pairs, s), M) for k, s in S.items()}
    np.savez(out / f"draws_a{a:g}.npz", **D)
    W = {k: float(v[0]) for k, v in D.items()}
    json.dump(dict(a=a, W=W, fold_info=INFO, convergence_failures=P.FAILS), open(out / f"a{a:g}.json", "w"), indent=1, default=float)
    print("A", a, {k: round(v, 6) for k, v in W.items()}, flush=True)


if __name__ == "__main__":
    main()
