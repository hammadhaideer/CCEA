"""Protocol 73: nuisance-only control. Usage: p73_nuisance.py TABLE SPLIT TEXT_DIR LABELS REF_DRAWS OUT_JSON"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import cqi_p1 as cq
import e10_text_acoustic as e10
import e11_at_b1 as e11
import p54_ccea as P
import cerm_p1 as R

table, split, text_dir, labels, ref, out = sys.argv[1:7]
assert not Path(out).exists(), "already run"
t = R.load(SimpleNamespace(table=Path(table), split=Path(split), text_dir=Path(text_dir), labels=Path(labels)))
score = np.full(len(t.y), np.nan)
for f, inner, outer in e10.fold_splits(t):
    logits, _, c = e10.fit_arm_fold(t, ("N",), inner, outer)
    score[outer[1]] = logits
    print("fold", f, "C", c, flush=True)
assert np.isfinite(score).all()
pairs = e11.Pairs(t.pid, t.y, t.duration)
M = cq.multiplicities(t, np.arange(len(t.y)), P.BOOT, P.BSEED)
n = cq.w_draws(*cq.person_credit(pairs, score), M)
z = np.load(ref)
res = {"protocol": "73_NUISANCE_ONLY", "W_N": float(n[0])}
for k in ("C2", "CCEA"):
    d = z[k] - n
    res[k] = {"W": float(z[k][0]), "minus_N": float(d[0]), "ci": [float(v) for v in np.quantile(d[1:], [.025, .975])]}
res["W_N_ci"] = [float(v) for v in np.quantile(n[1:], [.025, .975])]
res["pass"] = res["C2"]["ci"][0] > 0
json.dump(res, open(out, "x"), indent=1)
print(json.dumps(res))
