"""Protocol 41, DOLOS arm, device amendment only: runs dolos_compare4.py (sha256/16 d0f9872f957b244d) unchanged except
that the torch device is "cpu" instead of "cuda" (run on a machine without a GPU; the DOLOS inputs stay local). No method,
grid, seed, fold or metric changes. Usage: dolos_compare4_cpu.py DOLOS_ROOT FEATURES_NPZ OUT_JSON"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dolos_compare4 as D4  # noqa: E402  (patches dolos_compare with the protocol-41 methods)

DC = D4.DC


def neural_cpu(m, Xr_tr, ytr, gtr, Xr_te, lr, seed, dev):
    return D4.neural(m, Xr_tr, ytr, gtr, Xr_te, lr, seed, "cpu")


DC.neural = neural_cpu

if __name__ == "__main__":
    torch.set_num_threads(2)
    DC.main()
