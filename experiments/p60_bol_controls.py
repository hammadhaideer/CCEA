"""Protocol 60: addendum to P59 (Bag-of-Lies). Mechanism and selection controls on the SAME data, units, features, blocks and
participant folds as P59 (p59_bol.load, p59_bol.harness, p59_bol.assign_folds, 5 fold seeds 20261207 + r).
Written and hashed on 2026-12-07 BEFORE any Bag-of-Lies feature file or outcome exists, after the independent review
(run 20261207-110806) asked for these controls. P59 is unchanged and keeps its own pre-stated reading.

Arms (frozen P54 code, P.run, on the P59 harness; scores averaged over the 5 fold seeds, as P59):
  C2, CCEA            must reproduce P59's C2 and CCEA scores (consistency check; max abs difference reported)
  CCEA-g1             CCEA refit with identity shrinkage fixed at the pooled value (gamma_m = 1 for all modalities)
  CCEA-noW            CCEA refit without the within-person group
  CCEA-noE, CCEA-noI  CCEA refit without the specialist / interaction group
  C2-Wsel             C2 with C chosen by mean inner within-person AUROC over the SAME C2 grid (p59_bol.CS); ties -> smaller C
Metric and inference as P59: W (mean within-person AUROC over participants with both classes), participant-cluster bootstrap,
2,000 paired draws, seed 20261206.

PRE-STATED READING (before any outcome):
  K1 Selection control: CCEA - C2-Wsel in W >= +.010 with 95% lower bound > 0 -> a CCEA gain is not explained by C2's
     log-loss selection criterion; otherwise "not shown".
  K2 Identity shrinkage: CCEA - CCEA-g1 >= +.010 with lower bound > 0 -> adaptive identity shrinkage contributes; else "not shown".
  K3 Within-person group: CCEA - CCEA-noW >= +.010 with lower bound > 0 -> the W group contributes; else "not shown".
  Descriptive: CCEA - CCEA-noE, CCEA - CCEA-noI, C2-Wsel - C2, selected C of C2-Wsel per fold.
  K1-K3 are interpreted only together with P59's H1: if CCEA does not beat C2 (H1 NOT PROMISING), K2/K3 describe the
  components but cannot explain a gain that is absent. With ~34 participants intervals are wide; "not shown" is never "equal".
Outputs stay on AutoDL (0700); only results_P60.json (aggregates) leaves the server.
Usage: p60_bol_controls.py FEATURES_DIR ANNOTATIONS_CSV OUT_DIR"""
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

import p54_ccea as P
import p59_bol as B

KEEP = ("C2", "CCEA", "CCEA-g1", "CCEA-noW", "CCEA-noE", "CCEA-noI")
PAIRS = [("CCEA", "C2"), ("CCEA", "C2-Wsel"), ("CCEA", "CCEA-g1"), ("CCEA", "CCEA-noW"), ("CCEA", "CCEA-noE"),
         ("CCEA", "CCEA-noI"), ("C2-Wsel", "C2")]


def c2_wsel(t, E):
    y, pid = t.y, t.pid
    z = np.full(len(y), np.nan)
    sel = []
    for f, inner, (tr, te) in E.fold_splits(t):
        sc = np.zeros(len(B.CS))
        for a, b in inner:
            xa, xb = E.design(t, P.ALLB, a, b)
            for j, c in enumerate(B.CS):
                sc[j] += B.wmean(pid[b], y[b], E.fit_logits(xa, y[a], xb, c))
        j = int(np.argmax(sc))
        xa, xb = E.design(t, P.ALLB, tr, te)
        z[te] = E.fit_logits(xa, y[tr], xb, B.CS[j])
        sel.append(B.CS[j])
    return z, sel


def run(t):
    acc, csel = {}, []
    for r in range(B.R_SEEDS):
        t.fold = B.assign_folds(t.pid, B.FSEED + r)
        E = B.harness(t)
        S, _ = P.run(t, E)
        S = {k: S[k] for k in KEEP}
        S["C2-Wsel"], c = c2_wsel(t, E)
        csel.append(c)
        for k, v in S.items():
            assert np.isfinite(v).all(), (k, r)
            acc.setdefault(k, []).append(v)
        print("repeat", r, json.dumps({k: round(B.wmean(t.pid, t.y, v), 3) for k, v in S.items()}), flush=True)
    return {k: np.mean(v, 0) for k, v in acc.items()}, csel


def main():
    feat_dir, ann, out = sys.argv[1:4]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    os.chmod(out, 0o700)
    here = Path(__file__).parent
    h = lambda q: hashlib.sha256(Path(q).read_bytes()).hexdigest()  # noqa: E731
    t, _, _, _ = B.load(feat_dir, ann)
    t0 = time.time()
    S, csel = run(t)
    np.savez(out / "scores_P60.npz", keys=np.array(t.keys), **{k.replace("-", "_"): v for k, v in S.items()})
    Dw, Da, nboth = B.bootstrap(t, S)
    rule = lambda d: "PASS" if d["point"] >= .010 and d["ci95"][0] > 0 else "NOT SHOWN"  # noqa: E731
    pairs = {f"{a} - {b}": dict(W=B.ci(Dw[a] - Dw[b]), AUC=B.ci(Da[a] - Da[b])) for a, b in PAIRS}
    p59 = Path(out).parent / "P59_RESULTS" / "scores_P59.npz"
    consistency = None
    if p59.exists():
        z = np.load(p59)
        consistency = {k: float(np.abs(z[k.replace("-", "_")] - S[k]).max()) for k in ("C2", "CCEA")}
    res = dict(protocol="60_BOL_CONTROLS", arms={k: dict(W=B.ci(Dw[k]), AUC=B.ci(Da[k])) for k in S}, pairs=pairs,
               reading=dict(K1_CCEA_vs_C2Wsel=rule(pairs["CCEA - C2-Wsel"]["W"]), K2_CCEA_vs_g1=rule(pairs["CCEA - CCEA-g1"]["W"]),
                            K3_CCEA_vs_noW=rule(pairs["CCEA - CCEA-noW"]["W"])),
               n_with_both_classes=int(nboth), c2_wsel_C=csel, consistency_with_P59=consistency, fails_ccea=len(P.FAILS),
               seconds=time.time() - t0,
               manifest=dict(code={q: h(here / q) for q in ("p60_bol_controls.py", "p59_bol.py", "p54_ccea.py", "p54_isr.py")},
                             inputs=dict(features=h(Path(feat_dir) / "bol_features.npz"), annotations=h(ann)),
                             python=platform.python_version(), numpy=np.__version__, cmd=sys.argv))
    json.dump(res, open(out / "results_P60.json", "w"), indent=1)
    print(json.dumps(res["reading"]), "P60_DONE", flush=True)


if __name__ == "__main__":
    main()
