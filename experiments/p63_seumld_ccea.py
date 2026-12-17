"""Protocol 63: CCEA on SEUMLD (audio + video), EXPLORATORY real-data test of the unequal-prevalence case.
Written 2026-12-07 before any P63 outcome is computed. All 76 SEUMLD people were exposed in P52/RS/TR protocols, so
every SEUMLD number is development evidence, never confirmatory.

Why SEUMLD: per-person deception prevalence varies (lottery-assigned roles), unlike MDPE (9/21 for everyone), so the
between-person term of Eq. (split) is present; Proposition 1 predicts that pooled fitting can then follow person-level
shortcuts and shrink identity-laden within-person evidence. This is the condition the P58/P58b simulation isolates.

Design (fixed): answers with valid audio (as RS-1/RS-2/TR-1). Blocks: A = hand-crafted acoustics (43 + 5 quality) plus
WavLM-Base+ layer 9 time mean (speech block frozen 2026-12-05 22:44); V = hand-crafted visual (28 channels x mean/SD +
head motion) with zeros and a validity indicator where video is invalid. No text (SEUMLD transcripts are item-aliased;
director's scope: audio and video only). No question or position nuisance: on SEUMLD question identity alone reaches
W .903 (TR-1), so any question/position feature would leak the item. Instead every block is z-scored on training rows,
clipped at +-5 and centred by TRAINING question means (removes item main effects from features, label-free).
Folds: the P53-X outer person folds (5, tag 'p53x:', stratified by ever-lied) and inner person folds (4, 'p53x-in:').
Arms: the frozen P54 runner (p54_ccea.run) with MODS = (A, V): C2 (joint), CCEA, STACK, LR, ADAPT, CCEA-IND, CCEA-g1,
CCEA-noW/-noE/-noI, CCEA-noA/-noV, MISS/SWAP. gamma_T is not searched (no text block). Reference arm C2-PC: the same
joint logistic on two-way-centred features (question means, then each person's own mean; the RS 'all' design), i.e. the
strongest within-person reference already used on SEUMLD.
Metric: W = mean within-person AUROC over people with both classes (all pairs; SEUMLD has no duration matching);
2,000-draw person bootstrap stratified by outer fold, seed 20261206; paired differences on the same draws.
PRE-STATED READINGS:
  S1 PROMISING if CCEA - C2 >= +.010 with 95% lower bound > 0; LEVEL if |CCEA - C2| < .010; otherwise NOT PROMISING.
  S2 Mechanism (descriptive unless S1 PROMISING): CCEA - CCEA-noW and CCEA - CCEA-g1 attribute any gain to the W group.
  S3 CCEA vs C2-PC reported descriptively (different feature design).
  S4 Question-identity control ITEM (training lie rate of each question) gives the W reachable from item identity alone; reported
     next to C2/CCEA so item aliasing is visible (descriptive).
Outputs: results_P63.json (aggregates only). Usage: p63_seumld_ccea.py OUT_DIR | --synthetic"""
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p54_ccea as P  # noqa: E402
import p54_isr as I  # noqa: E402
from p54_ccea import logloss  # noqa: E402

import os  # noqa: E402
SEUMLD_TOOLS = os.environ.get("SEUMLD_TOOLS", "seumld_tools")  # folder with the SEUMLD helper modules
SEUMLD_ARCHIVE = os.environ.get("SEUMLD_ARCHIVE", "seumld_archive/original_archive")  # your licensed copy
sys.path.insert(0, os.path.join(SEUMLD_TOOLS, "reassess"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune53x as TUNE  # noqa: E402  (RS-1 per-block transform, reused unchanged)

P.ALLB, P.MODS = ("A", "V"), ("A", "V")
P.SPEC = {"A": ("A",), "V": ("V",)}
P.GT = (0.0,)
P.Resid.X.__defaults__ = (("E", "I", "W"), None, 1.0, P.MODS, False)  # mods default was bound to the 3-modality tuple
CS = (1e-4, 3e-4, 1e-3, 1e-2, 1e-1, 1.0)
BOOT, SEED = 2000, 20261206


def hfold(person, stratum, k, tag):  # identical to tune53x.folds
    f = {}
    for st in (1, 0):
        ps = sorted({p for p, s in zip(person, stratum) if s == st}, key=lambda p: hashlib.sha256(f"{tag}{p}".encode()).hexdigest())
        for j, p in enumerate(ps):
            f[p] = j % k
    return np.array([f[p] for p in person])


def harness(t, two_way=False):
    y, pid, q, n = t.y, t.pid, t.question, len(t.y)
    stratum = np.isin(pid, np.unique(pid[y == 1])).astype(int)
    outer = hfold(pid, stratum, 5, "p53x:")

    class E:
        @staticmethod
        def fold_splits(tt):
            for f in range(5):
                tr, te = np.flatnonzero(outer != f), np.flatnonzero(outer == f)
                ia = hfold(pid[tr], stratum[tr], 4, "p53x-in:")
                yield f, [(tr[ia != j], tr[ia == j]) for j in range(4)], (tr, te)

        @staticmethod
        def design(tt, blocks_, a, b):
            cols = []
            ta = np.zeros(n, bool)
            ta[a] = True
            for k in blocks_:
                X = tt.features[k].astype(float)
                # RS-1 treatment (tune53x.prep 'zclip','all'): a row with the whole block missing (invalid video, MISS test)
                # is unusable and becomes zeros + indicator; within usable rows, missing cells are imputed with the
                # training mean and get missing indicators; z-scored and clipped at +-5 on training rows.
                ok = ~np.isnan(X).all(1)
                fit = ta & ok
                Zu = TUNE.prep(X[ok], ta[ok], "zclip", "all")
                Z = np.zeros((n, Zu.shape[1]))
                Z[ok] = Zu
                for qq in np.unique(q):
                    i = (q == qq) & ok
                    if (fit & i).any():
                        Z[i] -= Z[fit & i].mean(0)
                if two_way:
                    for p in np.unique(pid):
                        i = (pid == p) & ok
                        if i.any():
                            Z[i] -= Z[i].mean(0)
                Z[~ok] = 0.0
                cols.append(Z)
                if not ok[a].all():
                    cols.append((~ok).astype(float)[:, None])
            Z = np.hstack(cols)
            return Z[a], Z[b]

        @staticmethod
        def fit_logits(xa, ya, xb, c):
            return LogisticRegression(C=c, max_iter=5000).fit(xa, ya).decision_function(xb)

        @staticmethod
        def fit_arm_fold(tt, blocks_, inner, outer_):
            L, oof = np.zeros(len(CS)), np.full((len(CS), n), np.nan)
            for a, b in inner:
                xa, xb = E.design(tt, blocks_, a, b)
                for j, c in enumerate(CS):
                    z = E.fit_logits(xa, y[a], xb, c)
                    oof[j, b] = z
                    L[j] += logloss(y[b], z)
            j = int(np.argmin(L))
            xa, xb = E.design(tt, blocks_, *outer_)
            return E.fit_logits(xa, y[outer_[0]], xb, CS[j]), oof[j, outer_[0]], CS[j]
    return E, outer


def per_person(s, y, pid):
    out = {}
    for p in np.unique(pid):
        i = pid == p
        a, b = s[i & (y == 1)], s[i & (y == 0)]
        if len(a) and len(b):
            d = a[:, None] - b[None]
            out[p] = float(((d > 0) + .5 * (d == 0)).mean())
    return out


def evaluate(S, y, pid, outer):
    per = {k: per_person(v, y, pid) for k, v in S.items()}
    people = sorted(per["C2"])
    fold_of = {p: int(outer[pid == p][0]) for p in people}
    M = {k: np.array([per[k][p] for p in people]) for k in S}
    rng = np.random.default_rng(SEED)
    groups = [np.array([i for i, p in enumerate(people) if fold_of[p] == f]) for f in range(5)]
    draws = np.zeros((BOOT, len(people)))
    for d in range(BOOT):
        for g in groups:
            if len(g):
                np.add.at(draws[d], rng.choice(g, len(g)), 1)
    w = draws / draws.sum(1, keepdims=True)
    res = {"n_informative": len(people), "W": {}}
    for k, v in M.items():
        bs = w @ v
        res["W"][k] = [float(v.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    pairs = [("CCEA", "C2"), ("CCEA", "CCEA-noW"), ("CCEA", "CCEA-g1"), ("CCEA", "CCEA-noE"), ("CCEA", "CCEA-noI"),
             ("CCEA", "ADAPT"), ("CCEA", "C2-PC"), ("C2-PC", "C2"), ("CCEA-IND", "CCEA"), ("CCEA", "ITEM"), ("C2", "ITEM")]
    res["diff"] = {}
    for a_, b_ in pairs:
        if a_ in M and b_ in M:
            dv = M[a_] - M[b_]
            bs = w @ dv
            res["diff"][f"{a_}-{b_}"] = [float(dv.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    return res


def run_all(t):
    E, outer = harness(t)
    S, INFO = P.run(t, E)
    E2, _ = harness(t, two_way=True)
    z = np.full(len(t.y), np.nan)
    for f, inner, (tr, te) in E2.fold_splits(t):
        z[te] = E2.fit_arm_fold(t, P.ALLB, inner, (tr, te))[0]
    S["C2-PC"] = z
    item = np.full(len(t.y), np.nan)  # question-identity control: training lie rate of the answer's question
    for f, inner, (tr, te) in E.fold_splits(t):
        base = t.y[tr].mean()
        rate = {qq: t.y[tr][t.question[tr] == qq].mean() for qq in np.unique(t.question[tr])}
        item[te] = [rate.get(qq, base) for qq in t.question[te]]
    S["ITEM"] = item
    for k, v in S.items():  # finite scores for every arm before W
        assert v is not None and np.isfinite(v).all(), (k, "non-finite scores")
    for f, info in INFO.items():  # a selection whose every candidate failed would silently pick the first setting
        for name, d in info.items():
            if isinstance(d, dict) and "n_settings" in d:
                assert d["n_nonfinite"] < d["n_settings"], (f, name, "no candidate converged")
    res = evaluate(S, t.y, t.pid, outer)
    d = res["diff"]["CCEA-C2"]
    res["S1"] = "PROMISING" if d[0] >= .010 and d[1] > 0 else "LEVEL" if abs(d[0]) < .010 else "NOT_PROMISING"
    res["fold_info"] = INFO
    res["fails_ccea"], res["fails_isr"] = P.FAILS, I.FAILS
    return res


def synthetic():
    rng = np.random.default_rng(0)
    Pn, Q = 40, 20
    pid, q = np.repeat(np.arange(Pn), Q), np.tile(np.arange(Q), Pn)
    prev = np.where(np.arange(Pn) < 28, rng.uniform(.2, .6, Pn), 0.0)
    y = (rng.random(Pn * Q) < prev[pid]).astype(int)
    ident = rng.normal(scale=4, size=Pn)
    A = rng.normal(size=(Pn * Q, 12))
    A[:, 0] += ident[pid] + .8 * y
    V = rng.normal(size=(Pn * Q, 6))
    V[rng.random(Pn * Q) < .1] = np.nan
    A[rng.random(Pn * Q) < .3, 5] = np.nan  # cell-level missingness as in SEUMLD hand-crafted audio
    V[:, 4] = np.nan  # a column missing everywhere, as in SEUMLD hand-crafted video
    t = SimpleNamespace(y=y, pid=pid, question=q, features={"A": A, "V": V})
    global BOOT
    BOOT = 200
    return run_all(t)


def real(out):
    root = Path(SEUMLD_ARCHIVE)
    st = Path(SEUMLD_TOOLS)
    for p in (st / "custodian", st / "c52", st / "c52" / "c2_generic_20261202", st / "reassess"):
        sys.path.insert(0, str(p))
    import csv
    import io
    import re
    import zipfile
    import private_bundle as pb
    import stage_b1 as b1
    import stage_b4 as b4
    from rs1_screen import raw_blocks
    from run_protocol52 import checked_join
    priv, pf = root / "private_c2", root / "private_fm"
    cfg = json.loads((priv / "config.json").read_text())
    cross = json.loads((priv / "crosswalk.json").read_text())["bindings"]
    npz = np.load(priv / "features.npz")
    arch = json.loads((root / "stage_a_report.json").read_text())["archive_sha256"]
    pb._verify(priv, (priv / "key.bin").read_bytes(), arch, hashlib.sha256((priv / "config.json").read_bytes()).hexdigest())
    wl, dn = np.load(pf / "rs1_wavlm.npz"), np.load(pf / "rs1_dino.npz")
    if list(wl["ids"]) != list(dn["ids"]) or len(wl["ids"]) != 3224:
        raise SystemExit("FM_ID_MISMATCH")
    fm = dict(ids=list(wl["ids"]), wl=wl["X"], dino=dn["F"], dn=dn["n"], e5=np.zeros((len(wl["ids"]), 1), np.float32))
    c = b1.load_tool(json.loads((root / "custody_log.json").read_text())["tool_sha256"])
    z = zipfile.ZipFile(root / "SEUMLD.zip")
    members = [i for i in z.infolist() if c.decoded(i) == cfg["index_path"]]
    if len(members) != 1:
        raise SystemExit("INDEX_MEMBER")
    rows = list(csv.reader(io.StringIO(z.read(members[0]).decode("utf-8-sig"))))
    head, body = rows[0], rows[1:]
    key_of = lambda b: f"{b['person']:0>3}_{b['question']}"  # noqa: E731
    keys = {key_of(b) for b in cross}
    idc = [j for j in range(len(head)) if {r[j] for r in body} == keys]
    lab = [j for j in range(len(head)) if j not in idc and not re.search(b4.PROTECTED["FOLD"], b4.norm(head[j]))
           and sorted(np.unique([r[j] for r in body], return_counts=True)[1].tolist()) == [1112, 2112]]
    if len(idc) != 1 or len(lab) != 1:
        raise SystemExit("TABLE_LAYOUT")
    u, cnt = np.unique([r[lab[0]] for r in body], return_counts=True)
    y, Pp, Qq = checked_join(npz["ids"], cross, ((k + 1, r[idc[0]], r[lab[0]]) for k, r in enumerate(body)), key_of,
                             str(u[np.argmax(cnt)]), str(u[np.argmin(cnt)]))
    ok = npz["audio_valid"].astype(bool)
    ids = [str(i) for i in np.asarray(npz["ids"])[ok]]
    vok = npz["video_valid"].astype(bool)[ok]
    raw = raw_blocks(np.c_[npz["audio"], npz["quality"]][ok], np.c_[npz["video_mean"], npz["video_sd"], npz["head_motion_proxy"]][ok],
                     vok, fm, ids)
    wl9, wok = raw["wl_L9"]
    A = np.c_[raw["hcA"][0], np.where(wok[:, None], wl9, np.nan)].astype(float)
    V = np.where(vok[:, None], raw["hcV"][0], np.nan).astype(float)  # invalid video -> zero rows + indicator in design()
    t = SimpleNamespace(y=np.asarray(y)[ok].astype(int), pid=np.asarray(Pp)[ok], question=np.asarray(Qq)[ok], features={"A": A, "V": V})
    t0 = time.time()
    res = run_all(t)
    res.update(protocol="63_SEUMLD_CCEA", runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               n_answers=int(len(t.y)), n_people=int(len(np.unique(t.pid))), dims={"A": A.shape[1], "V": V.shape[1]},
               seconds=time.time() - t0)
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "results_P63.json", "x") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("P63_DONE", res["W"]["C2"], res["W"]["CCEA"], res["diff"]["CCEA-C2"], res["S1"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--synthetic"]:
        r = synthetic()
        print(json.dumps({k: r[k] for k in ("W", "diff", "S1", "n_informative")}, indent=1))
        print("P63_SYNTHETIC_OK")
    else:
        real(sys.argv[1])
