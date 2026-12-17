"""Protocol 59: Bag-of-Lies (Gupta et al., CVPRW 2019) evaluation of C2, CCEA and the pairwise controls under UNEQUAL per-person
deception prevalence (participants chose when to lie), the condition that MDPE (9/21 for everyone) cannot test.
Written and hashed before any Bag-of-Lies outcome is seen (the feature extraction is label-free; labels are read only here).

Data. Finalised/User_*/run_*; User_12 excluded at discovery and asserted absent. Unit = run (one image description).
Blocks: N = [audio duration, ASR word count]; T_b = CLIP-text on the Whisper medium.en transcript (512); A = WavLM-Base+ mean+SD
(1,536); V = CLIP ViT-B/16 face crops mean+SD (1,536); G = gaze summary (16); E = EEG band power (39; missing for truncated files).
Each block is median-imputed and standardised on the training rows of its fold (the run's own fold never contributes to any
fitted statistic). Exception, inherited from frozen P54 and documented there: CCEA centres a test participant's runs on that
participant's own label-free feature mean; this shifts all of the person's scores equally and leaves W unchanged.
Primary modalities are T/A/V (with N); G and E enter only the secondary arm C2+GE.

Evaluation. Participant-disjoint 5-fold outer x 3-fold inner (GroupKFold on participants inside the outer training set),
participants assigned to outer folds by a seeded random permutation that uses no labels; R = 5 fold seeds (20261207 + r).
Scores are averaged over the 5 repeats per run, then evaluated once.
  W   = mean over participants with both classes of their within-person AUROC (primary metric, as MDPE)
  AUC = pooled run-level AUROC (reported, not primary: it rewards between-person prevalence prediction)
Participant-cluster bootstrap, 2,000 draws, seed 20261206, paired across arms (same draws).
Robustness: stimulus-disjoint folds (GroupKFold over stimulus groups = identical image hash or CLIP image cosine >= .95,
union-find), participants may cross folds; C2, CCEA, C2-PAIR, CCEA-PAIR; one deterministic GroupKFold split. Because a
participant's runs can be scored by different fold models, stimulus-disjoint W uses only lie-truth pairs of a participant whose
two runs fall in the SAME outer fold (one model ranks both). CCEA's inner cross-fitting stays participant-grouped (frozen
P54 code), so its inner selection is not fully stimulus-disjoint; this is reported as a limitation.
EEG subset: C2+GE - C2 is also reported on participants whose every run has finite EEG features.

Arms (all on identical folds): T-only, A-only, V-only (specialists = N + block, logistic, C chosen on inner folds);
C2 (joint logistic, N+T_b+A+V); CCEA (frozen P54 code); C2-PAIR and CCEA-PAIR (frozen P57 code); C2+GE (joint logistic
adding G and E); DDEP and ReDA (protocol-41 modules, blocks [N+T_b, A, V], lr from {1e-3, 3e-4} chosen on inner split 0 by W,
seeds 1-3 averaged; labelled ADAPTED).

PRE-STATED READING (before any outcome):
  H1 (primary, P54 rule): CCEA - C2 in W >= +.010 with 95% lower bound > 0  -> PROMISING, else NOT PROMISING.
  H2 (unequal prevalence): C2-PAIR - C2 in W >= +.010 with lower bound > 0 -> pairwise training helps; else not shown.
  Descriptive: CCEA-PAIR - C2, CCEA-PAIR - CCEA, DDEP - C2, ReDA - C2, C2+GE - C2, pooled AUROC of every arm,
  stimulus-disjoint W, per-person prevalence distribution, Spearman correlation between a participant's mean out-of-fold C2
  score and that participant's deception proportion (between-person signal).
  With 34 participants the intervals are wide; a non-significant difference is reported as "not shown", never as "equal".
Usage: p59_bol.py FEATURES_DIR ANNOTATIONS_CSV OUT_DIR | --synthetic"""
import csv
import json
import os
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p54_ccea as P  # noqa: E402
import p57_pair as Q7  # noqa: E402
from p54_ccea import logloss  # noqa: E402

CS = (1e-4, 3e-4, 1e-3, 1e-2, 1e-1, 1.0)
R_SEEDS = 5
FSEED = 20261207
BOOT, BSEED = 2000, 20261206
EXCLUDE = {12}


def harness(t, groups=None):
    """e10-compatible fold/design/fit functions. Folds: participant-disjoint from t.fold, or GroupKFold over `groups`."""
    y, n = t.y, len(t.y)

    class E:
        @staticmethod
        def fold_splits(tt):
            if groups is None:
                for f in range(5):
                    tr, te = np.flatnonzero(t.fold != f), np.flatnonzero(t.fold == f)
                    yield f, [(tr[a], tr[b]) for a, b in GroupKFold(3).split(tr, groups=t.pid[tr])], (tr, te)
            else:
                for f, (tr, te) in enumerate(GroupKFold(5).split(np.zeros(n), groups=groups)):
                    yield f, [(tr[a], tr[b]) for a, b in GroupKFold(3).split(tr, groups=groups[tr])], (tr, te)

        @staticmethod
        def design(tt, blocks_, a, b):
            x = np.hstack([tt.features[k] for k in blocks_]).astype(float)
            xa_, xb_ = x[a].copy(), x[b].copy()
            xa_n = np.where(np.isfinite(xa_), xa_, np.nan)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(xa_n, 0)
            med = np.where(np.isfinite(med), med, 0.0)
            xa_ = np.where(np.isfinite(xa_), xa_, med)
            xb_ = np.where(np.isfinite(xb_), xb_, med)
            m, s = xa_.mean(0), xa_.std(0)
            s = np.where(s > 1e-12, s, 1.0)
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


def wmean(pid, y, s):
    v = [roc_auc_score(y[pid == p], s[pid == p]) for p in np.unique(pid) if 0 < y[pid == p].sum() < (pid == p).sum()]
    return float(np.mean(v)) if v else np.nan


def neural_arms(t, E, dev):
    """DDEP and ReDA (protocol-41 modules) on blocks [N+T_b, A, V]; lr chosen on inner split 0 by W; seeds 1-3 averaged."""
    import pub_deception_baselines as PB
    y, n = t.y, len(t.y)
    S = {m: np.full(n, np.nan) for m in ("DDEP", "REDA")}
    for f, inner, (tr, te) in E.fold_splits(t):
        for m in S:
            a, b = inner[0]
            Xa = [E.design(t, bl, a, b) for bl in (("N", "T_b"), ("A",), ("V",))]
            best = max((1e-3, 3e-4), key=lambda lr: wmean(t.pid[b], y[b], np.mean(
                [PB.score4(PB.train4(m, [x[0] for x in Xa], y[a], lr, s, dev), [x[1] for x in Xa], dev, m) for s in (1, 2, 3)], 0)))
            Xo = [E.design(t, bl, tr, te) for bl in (("N", "T_b"), ("A",), ("V",))]
            S[m][te] = np.mean([PB.score4(PB.train4(m, [x[0] for x in Xo], y[tr], best, s, dev), [x[1] for x in Xo], dev, m)
                                for s in (1, 2, 3)], 0)
    return S


def assign_folds(pid, seed):
    """Label-free: participants in a seeded random order, dealt round-robin into 5 outer folds."""
    order = np.random.default_rng(seed).permutation(np.unique(pid))
    fold_of = {p: i % 5 for i, p in enumerate(order)}
    return np.array([fold_of[p] for p in pid])


def stimulus_groups(img_hash, S):
    n = len(img_hash)
    par = list(range(n))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    Sn = S / np.linalg.norm(S, axis=1, keepdims=True).clip(1e-12)
    ok = np.isfinite(Sn).all(1)
    C = Sn[ok] @ Sn[ok].T
    idx = np.flatnonzero(ok)
    for i in range(n):
        for j in range(i + 1, n):
            if img_hash[i] and img_hash[i] == img_hash[j]:
                par[find(i)] = find(j)
    for a_, b_ in zip(*np.nonzero(np.triu(C, 1) >= .95)):
        par[find(idx[a_])] = find(idx[b_])
    return np.array([find(i) for i in range(n)])


def run_all(t, dev, neural=True, repeats=R_SEEDS):
    y, n = t.y, len(t.y)
    Sacc, per_rep, info = {}, [], []
    for r in range(repeats):
        t.fold = assign_folds(t.pid, FSEED + r)
        E = harness(t)
        S, INFO = Q7.run(t, E)
        for m in P.MODS:
            S[m + "-only"] = np.full(n, np.nan)
        S["C2+GE"] = np.full(n, np.nan)
        for f, inner, (tr, te) in E.fold_splits(t):
            for m in P.MODS:
                S[m + "-only"][te] = E.fit_arm_fold(t, P.SPEC[m], inner, (tr, te))[0]
            S["C2+GE"][te] = E.fit_arm_fold(t, P.ALLB + ("G", "E"), inner, (tr, te))[0]
        if neural:
            S.update(neural_arms(t, E, dev))
        per_rep.append({k: wmean(t.pid, y, v) for k, v in S.items()})
        info.append({str(f): dict(CCEA=v["CCEA"], C2_PAIR=v["C2_PAIR"], CCEA_PAIR=v["CCEA_PAIR"]) for f, v in INFO.items()})
        for k, v in S.items():
            assert np.isfinite(v).all(), (k, r)
            Sacc.setdefault(k, []).append(v)
        print("repeat", r, json.dumps({k: round(v, 3) for k, v in per_rep[-1].items()}), flush=True)
    return {k: np.mean(v, 0) for k, v in Sacc.items()}, per_rep, info


def pauc(y, s, f=None):
    """Within-person AUROC as the mean over lie-truth pairs of 1[s+ > s-] + .5 1[s+ = s-]; with f, only pairs in the same fold."""
    d = s[y == 1][:, None] - s[y == 0][None, :]
    v = (d > 0) + .5 * (d == 0)
    if f is not None:
        m = f[y == 1][:, None] == f[y == 0][None, :]
        return float(v[m].mean()) if m.any() else np.nan
    return float(v.mean()) if v.size else np.nan


def bootstrap(t, S, fold=None):
    y, pid = t.y, t.pid
    ps = np.unique(pid)
    fp = (lambda p: None) if fold is None else (lambda p: fold[pid == p])  # noqa: E731
    both = [p for p in ps if np.isfinite(pauc(y[pid == p], np.zeros((pid == p).sum()), fp(p)))]
    au = {k: np.array([pauc(y[pid == p], s[pid == p], fp(p)) for p in both]) for k, s in S.items()}
    rows = {p: np.flatnonzero(pid == p) for p in ps}
    rng = np.random.default_rng(BSEED)
    bi = {p: i for i, p in enumerate(both)}
    Dw = {k: [v.mean()] for k, v in au.items()}
    Da = {k: [roc_auc_score(y, s)] for k, s in S.items()}
    for _ in range(BOOT):
        dr = rng.choice(ps, len(ps), replace=True)
        wi = [bi[p] for p in dr if p in bi]
        ri = np.concatenate([rows[p] for p in dr])
        for k, s in S.items():
            Dw[k].append(au[k][wi].mean() if wi else np.nan)
            Da[k].append(roc_auc_score(y[ri], s[ri]) if 0 < y[ri].sum() < len(ri) else np.nan)
    return {k: np.array(v) for k, v in Dw.items()}, {k: np.array(v) for k, v in Da.items()}, len(both)


def ci(d):
    return dict(point=float(d[0]), ci95=[float(np.nanquantile(d[1:], .025)), float(np.nanquantile(d[1:], .975))],
                n_nan_draws=int(np.isnan(d[1:]).sum()))


PAIRS = [("CCEA", "C2"), ("C2-PAIR", "C2"), ("CCEA-PAIR", "C2"), ("CCEA-PAIR", "CCEA"), ("DDEP", "C2"), ("REDA", "C2"),
         ("C2+GE", "C2"), ("C2", "T_b-only")]


def analyse(t, S, fold=None):
    Dw, Da, nboth = bootstrap(t, S, fold)
    res = {k: dict(W=ci(Dw[k]), AUC=ci(Da[k])) for k in S}
    pairs = {f"{a} - {b}": dict(W=ci(Dw[a] - Dw[b]), AUC=ci(Da[a] - Da[b])) for a, b in PAIRS if a in S and b in S}
    rule = lambda d: "PASS" if d["point"] >= .010 and d["ci95"][0] > 0 else "NOT SHOWN"  # noqa: E731
    verdict = dict(H1_CCEA_vs_C2="PROMISING" if rule(pairs["CCEA - C2"]["W"]) == "PASS" else "NOT PROMISING",
                   H2_C2PAIR_vs_C2=rule(pairs["C2-PAIR - C2"]["W"]))
    ps = np.unique(t.pid)
    # EEG exists for ~22 of 35 participants (Gupta et al. 2019, Table 2): C2+GE vs C2 is also reported on the
    # participants whose every run has observed EEG, so the gain is not driven by imputed rows.
    e_ok = np.isfinite(t.features["E"]).all(1)
    pe = [p for p in ps if e_ok[t.pid == p].all()]
    if len(pe) >= 5 and "C2+GE" in S and fold is None:
        m = np.isin(t.pid, pe)
        Dws, Das, nb = bootstrap(SimpleNamespace(y=t.y[m], pid=t.pid[m]), {k: S[k][m] for k in ("C2", "C2+GE")})
        pairs["C2+GE - C2 [EEG subset]"] = dict(W=ci(Dws["C2+GE"] - Dws["C2"]), AUC=ci(Das["C2+GE"] - Das["C2"]),
                                                n_participants=len(pe), n_with_both_classes=int(nb))
    prev = np.array([t.y[t.pid == p].mean() for p in ps])
    mean_c2 = np.array([S["C2"][t.pid == p].mean() for p in ps])
    rho, pv = spearmanr(mean_c2, prev)
    prevalence = dict(n_participants=int(len(ps)), n_with_both_classes=int(nboth), runs=int(len(t.y)),
                      deceptive_share=float(t.y.mean()), person_prevalence_quantiles=[float(q) for q in np.quantile(prev, [0, .25, .5, .75, 1])],
                      person_prevalence_sd=float(prev.std()), spearman_meanC2_vs_prevalence=dict(rho=float(rho), p=float(pv)))
    return res, pairs, verdict, prevalence


def load(feat_dir, ann):
    d = np.load(Path(feat_dir) / "bol_features.npz", allow_pickle=False)
    aud = {r["key"]: r for r in csv.DictReader(open(Path(feat_dir) / "bol_media_audit.csv", encoding="utf-8"))}
    lab = {}
    for r in csv.DictReader(open(ann, encoding="utf-8")):
        u = int(float(r["usernum"]))
        run = int(float(r["run"]))
        if u in EXCLUDE:
            continue
        lab[f"User_{u}/run_{run}"] = int(float(r["truth"]) == 0)  # truth = 1 means truthful; label 1 = deceptive
    keys = [str(k) for k in d["key"]]
    keep = np.array([k in lab for k in keys])
    keys = [k for k, ok in zip(keys, keep) if ok]
    pid = np.array([int(k.split("/")[0].split("_")[1]) for k in keys])
    assert not (pid == 12).any()
    N = np.array([[float(aud[k]["dur_audio"]), float(aud[k]["n_words"])] for k in keys])
    feats = dict(N=N, T_b=d["T"][keep], A=d["A"][keep], V=d["V"][keep], G=d["G"][keep], E=d["E"][keep])
    t = SimpleNamespace(y=np.array([lab[k] for k in keys]), pid=pid, features=feats, keys=keys)
    return t, np.array([aud[k]["image_sha16"] for k in keys]), d["S"][keep], len(lab) - len(keys)


def synthetic():
    """Engineering check: unequal prevalence + between-person direction opposing the within-person effect (Simpson).
    C2-PAIR must beat C2 on W; all arms finite; User exclusion and bootstrap run."""
    rng = np.random.default_rng(1)
    P_, Q = 34, 9
    pid = np.repeat(np.arange(P_), Q)
    prev = rng.uniform(.15, .85, P_)
    y = np.concatenate([rng.permutation((np.arange(Q) < max(1, min(Q - 1, round(q * Q)))).astype(int)) for q in prev])
    u = rng.normal(size=40)
    u /= np.linalg.norm(u)
    A = rng.normal(size=(len(y), 40)) + np.outer(1.2 * y - np.repeat(5 * prev, Q), u)
    feats = dict(N=rng.normal(size=(len(y), 2)), T_b=rng.normal(size=(len(y), 30)) + .6 * y[:, None] * (np.arange(30) == 0),
                 A=A, V=rng.normal(size=(len(y), 40)), G=rng.normal(size=(len(y), 16)), E=rng.normal(size=(len(y), 39)))
    feats["E"][rng.random(len(y)) < .1] = np.nan
    t = SimpleNamespace(y=y, pid=pid, features=feats)
    S, per_rep, _ = run_all(t, "cpu", neural=True, repeats=1)
    res, pairs, verdict, prev_ = analyse(t, S)
    print({k: round(v["W"]["point"], 3) for k, v in res.items()}, verdict)
    assert res["C2-PAIR"]["W"]["point"] > res["C2"]["W"]["point"] + .03, "pairwise should win in the Simpson world"
    g = stimulus_groups(np.array(["a", "a", "b"] + [""] * 3), np.vstack([np.eye(3), np.eye(3)]))
    assert g[0] == g[1] and g[0] != g[2]
    print("P59_SYNTHETIC_OK")


def main():
    if sys.argv[1:] == ["--synthetic"]:
        return synthetic()
    import hashlib
    import platform
    import torch
    feat_dir, ann, out = sys.argv[1:4]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    os.chmod(out, 0o700)
    here = Path(__file__).parent
    h = lambda q: hashlib.sha256(Path(q).read_bytes()).hexdigest()  # noqa: E731
    import scipy
    import sklearn
    fx = next((q for q in (here.parent / "bol_tools" / "bol_features.py", here / "bol_features.py") if q.exists()), None)
    manifest = dict(code={q: h(here / q) for q in ("p59_bol.py", "p57_pair.py", "p54_ccea.py", "p54_isr.py", "p53_joint.py",
                                                   "pub_deception_baselines.py")},
                    feature_extractor=dict(path=str(fx), sha256=h(fx) if fx else None),
                    inputs=dict(features=h(Path(feat_dir) / "bol_features.npz"), media_audit=h(Path(feat_dir) / "bol_media_audit.csv"),
                                annotations=h(ann)),
                    software=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                                  scipy=scipy.__version__, sklearn=sklearn.__version__, cuda=torch.version.cuda,
                                  device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
                    seeds=dict(folds=[FSEED + r for r in range(R_SEEDS)], bootstrap=BSEED, neural=[1, 2, 3],
                               stimulus_split="GroupKFold(5), deterministic"), cmd=sys.argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t, img, Simg, n_unlabelled = load(feat_dir, ann)
    print("runs", len(t.y), "participants", len(np.unique(t.pid)), "unlabelled feature rows", n_unlabelled, flush=True)
    t0 = time.time()
    S, per_rep, info = run_all(t, dev)
    np.savez(out / "scores_P59.npz", keys=np.array(t.keys), **{k.replace("-", "_").replace("+", "p"): v for k, v in S.items()})
    res, pairs, verdict, prevalence = analyse(t, S)
    # stimulus-disjoint robustness (one fold seed; participants may cross folds)
    g = stimulus_groups(img, Simg)
    sfold = np.zeros(len(g), int)
    for f, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(g)), groups=g)):
        sfold[te] = f
    Ss, _ = Q7.run(t, harness(t, groups=g))
    rs, ps_, sverd, _ = analyse(t, Ss, fold=sfold)
    n_noimg = int(sum((not h_) or (not np.isfinite(e_).all()) for h_, e_ in zip(img, Simg)))
    stim = dict(n_groups=int(len(np.unique(g))), runs_without_usable_stimulus=n_noimg, W_definition="same-fold pairs only",
                arms=rs, pairs=ps_, rule_readout=sverd)
    json.dump(dict(protocol="59_BAG_OF_LIES", runner_sha256=manifest["code"]["p59_bol.py"], verdict=verdict, prevalence=prevalence,
                   arms=res, pairs=pairs, per_repeat_W=per_rep, stimulus_disjoint=stim, fold_info=info,
                   convergence_failures=Q7.FAILS + P.FAILS, seconds=time.time() - t0, manifest=manifest),
              open(out / "results_P59.json", "w"), indent=1, default=float)
    print("VERDICT", verdict)
    for k, v in res.items():
        print(f"{k:10s} W {v['W']['point']:.3f} {v['W']['ci95']}  AUC {v['AUC']['point']:.3f}")
    for k, v in pairs.items():
        print(k, round(v["W"]["point"], 4), v["W"]["ci95"])
    print("prevalence", prevalence)


if __name__ == "__main__":
    main()
