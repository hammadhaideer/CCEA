"""Protocol 58b: mechanism controls for the P58 simulation (synthetic data only; no participant data).
Motivation: the independent audit of P58 (run 20261207-091209_p58_audit) showed that the P58 gap (C2 .628 vs CCEA .738 in the
equal / s_id=6 / a_w=.9 cell) does not by itself isolate the identity penalty of Proposition 1: CCEA also differs from C2 in its
specialist and interaction groups and in its search, and C2's selection criterion (pooled log-loss) changed its W in a post-hoc
check (.664 when C was chosen by inner W, at the lower grid edge).

Design: the four P58 cells with a_w = 0.9 and an identity-laden or Simpson direction (equal/6, unequal/6, simpson/6, simpson/0),
the same generator, seeds and folds as P58 (p58_sim.make, p58_sim.harness). Arms:
  C2, CCEA, and the frozen P54 refits on the CCEA settings selected on inner folds:
  CCEA-g1   identity shrinkage fixed at the pooled value (gamma_m = 1 for all modalities), everything else as selected
  CCEA-noW  without the within-person group;  CCEA-noE  without the specialist group;  CCEA-noI  without the interaction group
  C2-Wsel   C2 with C chosen by mean inner within-person AUROC over an extended grid 1e-7..1 (selection-criterion control)
PRE-STATED EXPECTATIONS (written before running):
  M1 In the three s_id = 6 cells, CCEA-g1 keeps less than half of the CCEA gain: W(CCEA-g1) - W(C2) < .5 (W(CCEA) - W(C2)).
  M2 In the three s_id = 6 cells, CCEA-noW keeps less than half of the CCEA gain.
  M3 In the three s_id = 6 cells, CCEA-noE and CCEA-noI stay within .02 of CCEA.
  M4 In the three s_id = 6 cells, C2-Wsel stays at least .03 below CCEA (the selection criterion alone does not close the gap).
  The simpson / s_id = 0 cell is reported descriptively (its between-person scatter is small).
Results are reported as simulation, never as evidence about real data.
Usage: p58b_mech.py OUT_JSON"""
import json
import sys
import time

import numpy as np

import p54_ccea as P
import p54_isr as I
from p54_isr import person_w
from p58_sim import harness, make

CELLS = [("equal", 6), ("unequal", 6), ("simpson", 6), ("simpson", 0)]
KEEP = ("C2", "CCEA", "CCEA-g1", "CCEA-noW", "CCEA-noE", "CCEA-noI")
CW = tuple(10.0 ** k for k in range(-7, 1))


def harness_imp(t):
    """p58_sim.harness plus training-median imputation in design(); identical on complete data. Needed because the frozen
    P54 run also evaluates a missing-modality test (NaN test features), which the P58 harness did not impute."""
    E = harness(t)
    base = E.design

    def design(tt, blocks_, a, b):
        x = np.hstack([tt.features[k] for k in blocks_]).astype(float)
        if not np.isnan(x).any():
            return base(tt, blocks_, a, b)
        med = np.nanmedian(x[a], 0)
        x = np.where(np.isnan(x), med, x)
        xa_, xb_ = x[a], x[b]
        m, s = xa_.mean(0), xa_.std(0) + 1e-12
        return (xa_ - m) / s, (xb_ - m) / s
    E.design = staticmethod(design)
    return E


def c2_wsel(t, E):
    """C2 with C selected by mean inner within-person AUROC (ties -> smaller C); same folds and design as C2."""
    y, pid = t.y, t.pid
    z = np.full(len(y), np.nan)
    sel = []
    for f, inner, (tr, te) in E.fold_splits(t):
        sc = np.zeros(len(CW))
        for a, b in inner:
            xa, xb = E.design(t, P.ALLB, a, b)
            for j, c in enumerate(CW):
                sc[j] += np.nanmean(person_w(pid[b], y[b], E.fit_logits(xa, y[a], xb, c)))
        j = int(np.argmax(sc))
        xa, xb = E.design(t, P.ALLB, tr, te)
        z[te] = E.fit_logits(xa, y[tr], xb, CW[j])
        sel.append(CW[j])
    return z, sel


def main():
    out = sys.argv[1]
    rows = []
    for regime, s_id in CELLS:
        for seed in range(3):
            t0 = time.time()
            t = make(1000 * seed + 7, 100, s_id, 0.9, regime)
            E = harness_imp(t)
            try:
                S, INFO = P.run(t, E)
                err = None
            except AssertionError as e:
                S, INFO, err = {}, {}, repr(e)
            zw, csel = c2_wsel(t, E)
            S = {k: S[k] for k in KEEP if k in S}
            S["C2-Wsel"] = zw
            W = {k: float(np.nanmean(person_w(t.pid, t.y, s))) for k, s in S.items()}
            rows.append(dict(regime=regime, s_id=s_id, a_w=0.9, seed=seed, W=W, error=err, c2_wsel_C=csel,
                             ccea_gam=[INFO[f]["ADAPT"].get("gam") for f in INFO] if INFO else None,
                             seconds=time.time() - t0))
            print(json.dumps(rows[-1], default=str), flush=True)
            json.dump(dict(protocol="58b_MECHANISM", rows=rows, fails_ccea=P.FAILS, fails_isr=I.FAILS), open(out, "w"),
                      indent=1, default=str)
    print("P58B_DONE")


if __name__ == "__main__":
    main()
