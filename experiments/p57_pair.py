"""Protocol 57: participant-conditioned pairwise training of C2 and of the CCEA residual (control requested by Professor Hu,
"is the residual redundant because it is trained with a pooled answer-level objective?"). 153 MDPE development participants;
40-person reserve untouched. Written and hashed before any outcome of this runner.

Novelty status (recorded before the run): the pairwise objective is RankNet / a pairwise conditional logit, and the
offset-paired residual loss equals the P42c RESID loss (fine-tuned text; failed 2026-11-29). P57 is a CONTROL, not a method claim.

Objective. For a fitting set with participants p, deceptive answers I_p+ and truthful answers I_p-:
    L_pair(w) = C * sum_p  1/(|I_p+||I_p-|) * sum_{i in I_p+, j in I_p-} softplus(-[(o_i - o_j) + (x_i - x_j)' w])  + 1/2 ||w||^2
(no intercept: it cancels in every pair; any per-person constant cancels too). o is a fixed offset (0 for C2-PAIR; the
cross-fitted C2 logit for CCEA-PAIR, exactly as in P54).

Arms (same outer/inner participant folds as P54, e10.fold_splits):
  C2         reference (P54 C2; reproduction asserted: W = .6208 +- .0005)
  C2-PAIR    joint linear model on [N, T_b, A, V] (e10.design) trained with L_pair, o = 0; C chosen on the 3 inner
             participant folds by inner pairwise loss; grid CP
  CCEA       P54 CCEA recomputed with the frozen P54 code (P.select_fold, P.Resid, P.fit_offset); W printed vs P54 .6192
  CCEA-PAIR  the SAME residual design as CCEA (groups, gamma, g_I and the W-block transform fixed at CCEA's selected values in
             each fold) trained with L_pair and the cross-fitted C2 offset; only the pairwise C is chosen, on the same inner
             splits and the same cross-fitted inner offsets, by inner pairwise loss of offset + Delta
CP = (1e-3, 1e-2, 1e-1, 1, 10, 100) (pair losses are per-person means summed over persons, so C is about 21x the logistic scale).

PRE-STATED READING (written before any outcome):
  PRIMARY: CCEA-PAIR is PROMISING only if CCEA-PAIR - C2 >= +.010 with 95% lower bound > 0 (participant-cluster bootstrap,
  2,000 draws, seed 20261206, paired, as P54). Otherwise NOT PROMISING.
  SECONDARY (descriptive): C2-PAIR - C2, CCEA-PAIR - CCEA, CCEA-PAIR - C2-PAIR, CCEA - C2 (must match P54 within bootstrap
  identity). Prediction stated in advance: under MDPE's equal per-person prevalence (9/21), Proposition 1 implies the pooled
  and the pairwise objectives differ mainly by the identity penalty, which CCEA's gamma already covers, so all arms are
  expected level with C2.
Outputs: results_P57.json (aggregates), scores_P57.npz (per-answer out-of-fold scores; AutoDL only, 0700).
Review (independent review, 2026-12-07) adjudicated before launch: inner validation folds are reused for the C2/specialist C,
CCEA design and pairwise C choices (the documented P54 shortcut; outer test rows and labels are never used); a guard stops
the run if every pairwise C fails on an inner split; the manifest hashes the text directory and lists missing code files.
Usage: p57_pair.py TABLE SPLIT TEXT_DIR LABELS OUT | --synthetic"""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p54_ccea as P  # noqa: E402
from p54_isr import person_w  # noqa: E402

CP = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
FAILS = []
CACHE = []


class RecResid(P.Resid):
    """P54 residual design, recording the inner caches built by P.select_fold (no change to the computation)."""

    def __init__(self, t, e10, a, b, off, ev):
        super().__init__(t, e10, a, b, off, ev)
        self.a, self.b = a, b
        CACHE.append(self)


P.Resid = RecResid


def pairs_of(pid, y):
    I, J, Wt = [], [], []
    for p in np.unique(pid):
        r = np.flatnonzero(pid == p)
        pos, neg = r[y[r] == 1], r[y[r] == 0]
        if len(pos) and len(neg):
            ii, jj = np.meshgrid(pos, neg, indexing="ij")
            I.append(ii.ravel()); J.append(jj.ravel()); Wt.append(np.full(ii.size, 1.0 / ii.size))
    return np.concatenate(I), np.concatenate(J), np.concatenate(Wt)


def pair_loss(y, pid, z):
    I, J, Wt = pairs_of(pid, y)
    v = np.logaddexp(0.0, -(z[I] - z[J])) * Wt
    return float(v.sum() / Wt.sum())


def fit_pair(xa, ya, pa, oa, xb, ob, c, tag):
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64, device=dev)  # noqa: E731
    I, J, Wt = pairs_of(pa, ya)
    xa_, xb_, oa_, ob_ = T(xa), T(xb), T(oa), T(ob)
    I_, J_, W_ = torch.as_tensor(I, device=dev), torch.as_tensor(J, device=dev), T(Wt)
    w = torch.zeros(xa_.shape[1], dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=10000, tolerance_grad=1e-9, tolerance_change=1e-14, history_size=50,
                            line_search_fn="strong_wolfe")

    def obj():
        z = oa_ + xa_ @ w
        return c * (W_ * torch.nn.functional.softplus(-(z[I_] - z[J_]))).sum() + 0.5 * (w * w).sum()

    def closure():
        opt.zero_grad()
        loss = obj()
        loss.backward()
        return loss

    opt.step(closure)
    opt.zero_grad()
    obj().backward()
    gn = float(w.grad.abs().max())
    if not np.isfinite(gn) or gn > P.TOL or not bool(torch.isfinite(w).all()):
        FAILS.append(dict(tag=tag, C=c, grad=gn))
        return None
    with torch.no_grad():
        return (ob_ + xb_ @ w).cpu().numpy()


def choose_pair(cands):
    """cands: list over CP of per-inner-split losses; returns index of the smallest mean (first minimum = stronger penalty)."""
    L = np.array([np.mean(v) if all(np.isfinite(v)) else np.inf for v in cands])
    assert np.isfinite(L).any(), "every pairwise C failed on some inner split"
    return int(np.argmin(L)), L


def run(t, e10):
    n, y, pid = len(t.y), t.y, t.pid
    S, INFO = {}, {}
    for f, inner, (tr, te) in e10.fold_splits(t):
        t0 = time.time()
        z2, oof2, c2 = e10.fit_arm_fold(t, P.ALLB, inner, (tr, te))
        sp = {m: e10.fit_arm_fold(t, P.SPEC[m], inner, (tr, te)) for m in P.MODS}
        Cs = {"C2": c2, **{m: sp[m][2] for m in P.MODS}}
        # C2-PAIR
        cand = []
        for c in CP:
            v = []
            for a, b in inner:
                xa, xb = e10.design(t, P.ALLB, a, b)
                z = fit_pair(xa, y[a], pid[a], np.zeros(len(a)), xb, np.zeros(len(b)), c, f"C2-PAIR inner f{f}")
                v.append(np.inf if z is None else pair_loss(y[b], pid[b], z))
            cand.append(v)
        jp, Lp = choose_pair(cand)
        xa, xb = e10.design(t, P.ALLB, tr, te)
        zp = fit_pair(xa, y[tr], pid[tr], np.zeros(len(tr)), xb, np.zeros(len(te)), CP[jp], f"C2-PAIR outer f{f}")
        # CCEA (frozen P54 code) and CCEA-PAIR on the same inner caches
        CACHE.clear()
        sel, info = P.select_fold(t, e10, inner, tr, te, Cs)
        caches = list(CACHE)
        assert len(caches) == len(inner)
        Cl, kw = sel["CCEA"]
        cand = []
        for c in CP:
            v = []
            for R in caches:
                xa_, xb_ = R.X(Cl, **kw)
                z = fit_pair(xa_, y[R.a], pid[R.a], R.oa, xb_, R.ob, c, f"CCEA-PAIR inner f{f}")
                v.append(np.inf if z is None else pair_loss(y[R.b], pid[R.b], z))
            cand.append(v)
        jr, Lr = choose_pair(cand)
        CACHE.clear()
        R = P.Resid(t, e10, tr, te, (oof2, z2), {m: (sp[m][1], sp[m][0]) for m in P.MODS})
        xa_, xb_ = R.X(Cl, **kw)
        zc = P.fit_offset(xa_, y[tr], R.oa, xb_, R.ob, Cl, f"CCEA refit f{f}")
        zr = fit_pair(xa_, y[tr], pid[tr], R.oa, xb_, R.ob, CP[jr], f"CCEA-PAIR outer f{f}")
        out = {"C2": z2, "C2-PAIR": zp, "CCEA": zc, "CCEA-PAIR": zr}
        for k, v in out.items():
            assert v is not None, (k, f, "outer fit failed to converge")
            S.setdefault(k, np.full(n, np.nan))[te] = v
        edge = lambda j: "lower" if j == 0 else "upper" if j == len(CP) - 1 else "interior"  # noqa: E731
        INFO[f] = dict(C_outer=Cs, CCEA=info["CCEA"], ADAPT=info["ADAPT"],
                       C2_PAIR=dict(C=CP[jp], edge=edge(jp), inner_loss=[float(x) for x in Lp]),
                       CCEA_PAIR=dict(C=CP[jr], edge=edge(jr), inner_loss=[float(x) for x in Lr]),
                       seconds=time.time() - t0)
        print("fold", f, json.dumps(INFO[f], default=float), flush=True)
    for k, v in S.items():
        assert np.isfinite(v).all(), k
    return S, INFO


PAIRS = [("CCEA-PAIR", "C2"), ("C2-PAIR", "C2"), ("CCEA-PAIR", "CCEA"), ("CCEA-PAIR", "C2-PAIR"), ("CCEA", "C2")]


def evaluate(t, S, cq, e11):
    from sklearn.metrics import roc_auc_score
    pairs = e11.Pairs(t.pid, t.y, t.duration)
    M = cq.multiplicities(t, np.arange(len(t.y)), P.BOOT, P.BSEED)
    D = {k: cq.w_draws(*cq.person_credit(pairs, s), M) for k, s in S.items()}
    ci = lambda d: dict(point=float(d[0]), ci95=[float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))])  # noqa: E731
    folds = np.unique(t.fold)
    res = {k: dict(W=ci(D[k]), pooled_auroc=float(roc_auc_score(t.y, s)),
                   W_fold=[float(person_w(t.pid[t.fold == f], t.y[t.fold == f], s[t.fold == f]).mean()) for f in folds])
           for k, s in S.items()}
    Pp = {f"{a} - {b}": ci(D[a] - D[b]) for a, b in PAIRS}
    p = Pp["CCEA-PAIR - C2"]
    return res, Pp, dict(primary="PROMISING" if p["point"] >= .010 and p["ci95"][0] > 0 else "NOT PROMISING")


def synthetic():
    """Engineering check (no participant data).
    (1) gradient of the pairwise objective against finite differences;
    (2) invariance: adding a per-person constant to every feature leaves C2-PAIR scores' within-person order unchanged;
    (3) unequal prevalence with a between-person component that opposes the within-person effect (Simpson setting):
        C2-PAIR must beat pooled C2 by > .03 W; with equal prevalence and no such component they must be within .03."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    rng = np.random.default_rng(0)
    # (1) gradient check on a tiny problem
    import torch
    xa = rng.normal(size=(24, 4)); ya = np.tile([1, 0, 1, 0, 0, 1], 4); pa = np.repeat(np.arange(4), 6); oa = rng.normal(size=24)
    I, J, Wt = pairs_of(pa, ya)
    w0 = rng.normal(size=4) * .3

    def f_np(w):
        z = oa + xa @ w
        return 2.0 * (Wt * np.logaddexp(0, -(z[I] - z[J]))).sum() + .5 * w @ w
    wt = torch.tensor(w0, requires_grad=True)
    z = torch.tensor(oa) + torch.tensor(xa) @ wt
    (2.0 * (torch.tensor(Wt) * torch.nn.functional.softplus(-(z[I] - z[J]))).sum() + .5 * (wt * wt).sum()).backward()
    num = np.array([(f_np(w0 + e) - f_np(w0 - e)) / 2e-6 for e in np.eye(4) * 1e-6])
    assert np.allclose(num, wt.grad.numpy(), atol=1e-5), (num, wt.grad)

    def world(P_, Q, unequal, simpson):
        pid = np.repeat(np.arange(P_), Q)
        prev = rng.uniform(.15, .85, P_) if unequal else np.full(P_, 9 / 21)
        y = np.concatenate([rng.permutation((np.arange(Q) < round(q * Q)).astype(int)) for q in prev])
        x = rng.normal(size=(P_ * Q, 10))
        x[:, 0] += .8 * y + (np.repeat(-6.0 * prev, Q) if simpson else 0)
        x[:, 1] += np.repeat(rng.normal(scale=3, size=P_), Q)
        return pid, y, x

    def score(pid, y, x):
        fold = pid % 5
        Sc, Sp = np.full(len(y), np.nan), np.full(len(y), np.nan)
        for f in range(5):
            tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            m, s = x[tr].mean(0), x[tr].std(0)
            xa_, xb_ = (x[tr] - m) / s, (x[te] - m) / s
            Sc[te] = LogisticRegression(C=1.0, max_iter=5000).fit(xa_, y[tr]).decision_function(xb_)
            Sp[te] = fit_pair(xa_, y[tr], pid[tr], np.zeros(len(tr)), xb_, np.zeros(len(te)), 10.0, "syn")
        w = lambda s_: float(np.nanmean(person_w(pid, y, s_)))  # noqa: E731
        return w(Sc), w(Sp), Sp
    pid, y, x = world(80, 20, True, True)
    wc, wp, sp = score(pid, y, x)
    print("simpson/unequal: C2", round(wc, 3), "C2-PAIR", round(wp, 3))
    assert wp > wc + .03, (wc, wp)
    x2 = x + np.repeat(rng.normal(scale=5, size=(80, 1)), 20, 0)
    _, wp2, _ = score(pid, y, x2)
    assert abs(wp2 - wp) < .02, (wp, wp2)
    pid, y, x = world(80, 21, False, False)
    wc, wp, _ = score(pid, y, x)
    print("equal prevalence: C2", round(wc, 3), "C2-PAIR", round(wp, 3))
    assert abs(wp - wc) < .03, (wc, wp)
    print("P57_SYNTHETIC_OK")


def main():
    if sys.argv[1:] == ["--synthetic"]:
        return synthetic()
    import cerm_p1 as R
    import cqi_p1 as cq
    import e10_text_acoustic as e10
    import e11_at_b1 as e11
    import hashlib
    import platform
    import sklearn
    import torch
    table, split, text_dir, labels, out = sys.argv[1:6]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    os.chmod(out, 0o700)

    def h(q):
        q = Path(q)
        if q.is_file():
            return hashlib.sha256(q.read_bytes()).hexdigest()
        return hashlib.sha256("".join(f"{r.relative_to(q)}:{h(r)};" for r in sorted(q.rglob("*")) if r.is_file()).encode()).hexdigest()
    here = Path(__file__).parent
    manifest = dict(code={q: h(here / q) for q in ("p57_pair.py", "p54_ccea.py", "p54_isr.py", "p53_joint.py",
                                                   "e10_text_acoustic.py", "cerm_p1.py", "cqi_p1.py", "e11_at_b1.py")
                          if (here / q).exists()},
                    code_missing=[q for q in ("p57_pair.py", "p54_ccea.py", "p54_isr.py", "p53_joint.py", "e10_text_acoustic.py",
                                              "cerm_p1.py", "cqi_p1.py", "e11_at_b1.py") if not (here / q).exists()],
                    inputs={"table": h(table), "split": h(split), "labels": h(labels),
                            "text_dir_files": len(list(Path(text_dir).iterdir())), "text_dir": h(text_dir)},
                    software=dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                                  torch=torch.__version__, device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                                  E10_SOLVER=os.environ.get("E10_SOLVER")),
                    seeds=dict(bootstrap=P.BSEED), grid=CP, cmd=sys.argv, out=str(out))
    t = R.load(SimpleNamespace(table=Path(table), split=Path(split), text_dir=Path(text_dir), labels=Path(labels)))
    print("n", len(t.y), "dims", {k: v.shape[1] for k, v in t.features.items()}, flush=True)
    u = np.unique(t.pid)
    assert all(len(np.unique(t.fold[t.pid == q])) == 1 for q in u), "participant in more than one outer fold"
    S, INFO = run(t, e10)
    np.savez(out / "scores_P57.npz", **{k.replace("-", "_"): v for k, v in S.items()})
    res, pairs, verdict = evaluate(t, S, cq, e11)
    assert abs(res["C2"]["W"]["point"] - .6208) < .0005, ("C2 not reproduced", res["C2"]["W"])
    json.dump(dict(protocol="57_PAIRWISE_CONTROL", runner_sha256=manifest["code"]["p57_pair.py"], n_answers=int(len(t.y)),
                   n_people=int(len(u)), verdict=verdict, arms=res, pairs=pairs, fold_info=INFO,
                   convergence_failures=FAILS + P.FAILS, manifest=manifest),
              open(out / "results_P57.json", "w"), indent=1, default=float)
    print("VERDICT", verdict)
    for k, v in res.items():
        print(k, round(v["W"]["point"], 4), v["W"]["ci95"])
    for k, v in pairs.items():
        print(k, round(v["point"], 4), v["ci95"])


if __name__ == "__main__":
    main()
