"""Protocol 41, MDPE arm: published deception-detection fusion modules (pub_deception_baselines.py) under the protocol-29
harness (fusion_baselines.py: blocks, inner_w, LRS, seeds, bootstrap). Only the model and loss differ.
Usage: fusion_baselines4.py TABLE SPLIT TEXT LABELS OUT"""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cerm_p1 as R  # noqa: E402
import cqi_p1 as cq  # noqa: E402
import e10_text_acoustic as e10  # noqa: E402
import e11_at_b1 as e11  # noqa: E402
import fusion_baselines as FB  # noqa: E402
import pub_deception_baselines as PB  # noqa: E402


def main():
    table, split, text_dir, labels, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    os.chmod(out, 0o700)
    torch.set_num_threads(4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = R.load(SimpleNamespace(table=Path(table), split=Path(split), text_dir=Path(text_dir), labels=Path(labels)))
    n = len(t.y)
    S = {m: {sd: np.full(n, np.nan) for sd in (1, 2, 3)} for m in PB.METHODS}
    C2 = np.full(n, np.nan)
    meta = {m: {} for m in PB.METHODS}
    for f, inner, (tr, te) in e10.fold_splits(t):
        C2[te] = e10.fit_arm_fold(t, ("N", "T_b", "A", "V"), inner, (tr, te))[0]
        a, b = inner[0]
        Xa, Xb = FB.blocks(t, a, b)
        Xtr, Xte = FB.blocks(t, tr, te)
        for m in PB.METHODS:
            t0 = time.time()
            res = {lr: FB.inner_w(t, b, PB.score4(PB.train4(m, Xa, t.y[a], lr, 1, dev), Xb, dev, m)) for lr in FB.LRS}
            lr = max(res, key=res.get)
            for sd in (1, 2, 3):
                S[m][sd][te] = PB.score4(PB.train4(m, Xtr, t.y[tr], lr, sd, dev), Xte, dev, m)
            meta[m][f] = dict(lr=lr, inner=res, seconds=time.time() - t0)
            print("fold", f, m, meta[m][f], flush=True)
    pairs = e11.Pairs(t.pid, t.y, t.duration)
    M = cq.multiplicities(t, np.arange(n), FB.BOOT, FB.BSEED)

    def Wd(s):
        c, k = cq.person_credit(pairs, s)
        return cq.w_draws(c, k, M)

    ci = lambda d: dict(point=float(d[0]), ci95=[float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))])  # noqa: E731
    dc2 = Wd(C2)
    res = dict(protocol="41_PUBLISHED_DECEPTION_BASELINES_MDPE", runner=__file__, C2=ci(dc2), methods={})
    from sklearn.metrics import average_precision_score, roc_auc_score
    for m in PB.METHODS:
        assert all(np.isfinite(S[m][sd]).all() for sd in (1, 2, 3)), m
        d = [Wd(S[m][sd]) for sd in (1, 2, 3)]
        dm = np.mean(d, 0)
        ens_s = np.mean([S[m][sd] for sd in (1, 2, 3)], 0)
        res["methods"][m] = dict(W_seedmean=ci(dm), W_per_seed=[float(x[0]) for x in d], W_ensemble=ci(Wd(ens_s)),
                                 minus_C2=ci(dm - dc2), pooled_auroc_ens=float(roc_auc_score(t.y, ens_s)),
                                 ap_ens=float(average_precision_score(t.y, ens_s)),
                                 lr=[meta[m][f]["lr"] for f in sorted(meta[m])],
                                 seconds=float(sum(v["seconds"] for v in meta[m].values())))
    json.dump(res, open(f"{out}/PUB_DECEPTION_BASELINES_MDPE.json", "w"), indent=1)
    for m, v in res["methods"].items():
        print(m, round(v["W_seedmean"]["point"], 4), v["W_seedmean"]["ci95"], "minus C2", round(v["minus_C2"]["point"], 4))


if __name__ == "__main__":
    main()
