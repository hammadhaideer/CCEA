"""Protocol 41, DOLOS arm: the modules of pub_deception_baselines.py on the protocol-30 DOLOS harness (dolos_compare.py,
imported; only the method list and dispatch change, exactly as in dolos_compare3.py). Aggregates only.
Usage: dolos_compare4.py DOLOS_ROOT FEATURES_NPZ OUT_JSON"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dolos_compare as DC  # noqa: E402
import pub_deception_baselines as PB  # noqa: E402

_orig = DC.neural


def neural(m, Xr_tr, ytr, gtr, Xr_te, lr, seed, dev):
    if m not in PB.METHODS:
        return _orig(m, Xr_tr, ytr, gtr, Xr_te, lr, seed, dev)
    Xtr, Xte = zip(*[DC.std(a, b) for a, b in zip(Xr_tr, Xr_te)])
    return PB.score4(PB.train4(m, list(Xtr), np.asarray(ytr), lr, seed, dev), list(Xte), dev, m)


DC.neural = neural
DC.NEURAL = PB.METHODS
DC.LIN = {"T+A+V": DC.LIN["T+A+V"]}

if __name__ == "__main__":
    torch.set_num_threads(2)
    DC.main()
