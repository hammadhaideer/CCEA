"""Reimplementation of the official MDPE benchmark model (Cai et al., ACM MM 2025; github.com/cai-cong/MDPE model.py/main.py, read 2026-11-25)
on OUR participant-disjoint folds (the official code validates within participants and has no test set).
Official model: per-modality mean pooling -> concat -> Linear(d,512) -> ReLU -> Dropout(.3) -> Linear(512,64) -> ReLU -> Dropout(.3) -> Linear(64,2);
CE loss; Adam lr 1e-4; batch 64; 300 epochs (main.py defaults). Official default inputs: Baichuan-13B (5120) + CLIP ViT-B16 (512) +
Chinese-HuBERT-base (768) + personality (60) + emotion (128).
Deviations (stated): personality-60 and emotion-128 inputs are not available per answer to us and are omitted (person-level personality
cannot reorder a person's answers); HuBERT uses our E2a equal-layer mean (official layer choice not stated in code); inputs standardised
with training-fold statistics; no early stopping (official selects on a within-person validation split, which is not participant-disjoint).
Variants: AVT (official default modalities) and T (text only). Seeds 1, 2, 3. Usage: mdpe_official_baseline.py TABLE SPLIT TEXT LABELS OUT_JSON"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cerm_p1 as R  # noqa: E402
import cqi_p1 as cq  # noqa: E402
import e10_text_acoustic as e10  # noqa: E402
import e11_at_b1 as e11  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

SEEDS = (1, 2, 3)


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Dropout(.3), nn.Linear(512, 64), nn.ReLU(), nn.Dropout(.3), nn.Linear(64, 2))

    def forward(self, x):
        return self.f(x)


def fit_predict(xtr, ytr, xte, seed, dev):
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = xtr.mean(0), xtr.std(0); sd[sd == 0] = 1
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    m = Net(xtr.shape[1]).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    X, Y = torch.tensor(xtr, dtype=torch.float32, device=dev), torch.tensor(ytr, dtype=torch.long, device=dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(300):
        m.train()
        for idx in torch.randperm(len(X), generator=g).split(64):
            opt.zero_grad()
            nn.functional.cross_entropy(m(X[idx]), Y[idx]).backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        o = m(torch.tensor(xte, dtype=torch.float32, device=dev))
    return (o[:, 1] - o[:, 0]).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    for a in ("table", "split", "text_dir", "labels", "out"):
        ap.add_argument(a, type=Path)
    a = ap.parse_args()
    torch.use_deterministic_algorithms(False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = R.load(a)
    with np.load(a.table) as z:
        sel = np.isin(z["qid"].astype(int), np.arange(4, 25))
        b16 = z["VG_B16"][sel][:, :512].astype(float)  # time-mean part of the CLIP-B16 mean+SD vector
    hub = np.full((len(t.y), 768), np.nan)
    root = Path(a.table).parent / "features_e2a"
    for i, (p, o, q) in enumerate(zip(t.pid, t.order, t.qid)):
        f = root / f"{p:03d}" / "hubert" / f"{p:03d}-{o}-{q}.npz"
        if f.exists():
            hub[i] = np.load(f)["mean"]
    miss = int(np.isnan(hub).any(1).sum())
    hub = np.where(np.isfinite(hub), hub, np.nanmedian(hub, 0))
    T = np.where(np.isfinite(t.features["T_b"]), t.features["T_b"], 0.0)
    X = {"AVT": np.hstack([T, b16, hub]), "T": T}
    splits = list(e10.fold_splits(t))
    n = len(t.y)
    pairs = e11.Pairs(t.pid, t.y, t.duration)
    M = cq.multiplicities(t, np.arange(n), 2000, 20261138)
    res = {}
    for name, x in X.items():
        seed_scores = []
        for seed in SEEDS:
            s = np.full(n, np.nan)
            for f, inner, (tr, te) in splits:
                s[te] = fit_predict(x[tr], t.y[tr], x[te], seed, dev)
            seed_scores.append(s)
        per_seed = []
        for s in seed_scores:
            c, k = cq.person_credit(pairs, s)
            d = cq.w_draws(c, k, M)
            per_seed.append(dict(W=float(d[0]), ci95=[float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))],
                                 pooled_AUROC=float(roc_auc_score(t.y, s))))
        ens = np.mean([(s - s.mean()) / s.std() for s in seed_scores], 0)
        c, k = cq.person_credit(pairs, ens)
        d = cq.w_draws(c, k, M)
        res[name] = dict(per_seed=per_seed, W_mean_over_seeds=float(np.mean([p["W"] for p in per_seed])),
                         W_sd_over_seeds=float(np.std([p["W"] for p in per_seed], ddof=1)),
                         seed_average_score=dict(W=float(d[0]), ci95=[float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))]),
                         params=int(sum(p.numel() for p in Net(x.shape[1]).parameters())), input_dim=int(x.shape[1]))
    out = dict(note="MDPE official benchmark model reimplemented on our participant-disjoint folds (deviations in docstring)",
               hubert_missing_rows=miss, device=dev, results=res)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
