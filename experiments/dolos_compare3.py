"""Protocol 30, addendum (2026-11-26 08:05, before any outcome): the four methods of fusion_baselines3.py on the same
DOLOS fit cohort, source-group folds, standardisation, learning-rate selection, seeds and source-group bootstrap as
dolos_compare.py (imported; only the method list and the dispatch are changed). Aggregates only.
Usage: dolos_compare3.py DOLOS_ROOT FEATURES_NPZ OUT_JSON"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dolos_compare as DC  # noqa: E402
import fusion_baselines3 as FB3  # noqa: E402

_orig = DC.neural


def neural(m, Xr_tr, ytr, gtr, Xr_te, lr, seed, dev):
    if m not in FB3.METHODS:
        return _orig(m, Xr_tr, ytr, gtr, Xr_te, lr, seed, dev)
    Xtr, Xte = zip(*[DC.std(a, b) for a, b in zip(Xr_tr, Xr_te)])
    return FB3.score3(FB3.train3(m, list(Xtr), np.asarray(ytr), lr, seed, dev, np.asarray(gtr)), list(Xte), dev)


DC.neural = neural
DC.NEURAL = FB3.METHODS
DC.LIN = {"T+A+V": DC.LIN["T+A+V"]}

if __name__ == "__main__":
    torch.set_num_threads(2)
    DC.main()
