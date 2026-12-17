"""Protocol 41 (written 2026-12-06 before any outcome): published DECEPTION-DETECTION fusion modules re-implemented on our
frozen per-answer representations, under exactly the protocol-29 (MDPE) and protocol-30 (DOLOS) harnesses: same folds,
standardisation, learning-rate selection on inner split 0 from {1e-3, 3e-4}, seeds 1-3, metric and bootstrap. Only the fusion
module and its loss come from the papers; encoders are the shared frozen representations, so every row is labelled ADAPTED
(the papers fine-tune their own backbones on raw video/audio). Aggregates only leave AutoDL.

Modules (equation numbers refer to the papers' full texts read on 2026-12-06):
  REDA     Zhuo et al. 2026, JKSU-CIS 38:730 (ReDA), Sec. 3.3-3.4. Per-modality projection z_m = LN(Drop(W_m h_m)) (Eq. 14,
           D = 64 because the paper does not state D), discrepancy d = |z_i - z_j| and agreement s = z_i * z_j (Eq. 15),
           u = concat[z, d, s] (Eq. 16), alpha = softmax(W2 relu(W1 u)) (Eq. 17), z = sum_m alpha_m z_m (Eq. 18),
           o = Wc relu(Wf z) (Eq. 19), loss = CE - lambda H[alpha] with lambda = .1 (Eqs. 20-22), Adam wd 1e-4, gradient-norm
           clip 5.0, 20 epochs (paper). REDA uses all three modalities with d, s for each of the 3 pairs (our tri-modal
           extension); REDA-AV is the paper's audio-visual configuration (A and V only).
  DDEP     Zheng et al. 2026, ACL (DDEP), Sec. 4.2-4.6, deception task only. mu_m = f_mu(h_m), sigma_m = softplus(f_sigma(h_m))
           (Eq. 4; the paper's GRUs become MLPs because our inputs are pooled vectors; sigma_m is a scalar per answer),
           w_m = (1/sigma_m) / sum_j (1/sigma_j) (Eq. 5), h_f = sum_m w_m mu_m (Eq. 6), three FC layers (Eq. 9); alignment
           loss sum_m MSE(sigma_m, CE(p_m, y)) with per-modality heads p_m (Eq. 7); sorting loss
           sum_{m != j} max(0, (sigma_m - sigma_j) - beta (w_m - w_j)) (Eq. 8); L = L_cls + l1 L_ali + l2 L_sor (Eq. 10).
           l1 = l2 = beta = 1 because the paper does not report them. Epochs = harness default (30).
"""
import numpy as np
import torch
import torch.nn as nn

METHODS = ("REDA", "REDA-AV", "DDEP")
D, BS, WD = 64, 128, 1e-4
EPOCHS = {"REDA": 20, "REDA-AV": 20, "DDEP": 30}
LAM_H, CLIP = 0.1, 5.0
L1, L2, BETA = 1.0, 1.0, 1.0


class ReDA(nn.Module):
    def __init__(self, dims):
        super().__init__()
        k = len(dims)
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(d, D), nn.Dropout(0.3), nn.LayerNorm(D)) for d in dims])
        npairs = k * (k - 1) // 2
        self.w = nn.Sequential(nn.Linear(D * (k + 2 * npairs), D), nn.ReLU(), nn.Linear(D, k))
        self.cls = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, 1))

    def forward(self, xs):
        z = [p(x) for p, x in zip(self.proj, xs)]
        pairs = [(i, j) for i in range(len(z)) for j in range(i + 1, len(z))]
        u = torch.cat(z + [(z[i] - z[j]).abs() for i, j in pairs] + [z[i] * z[j] for i, j in pairs], 1)
        a = torch.softmax(self.w(u), 1)
        f = sum(a[:, m:m + 1] * z[m] for m in range(len(z)))
        return self.cls(f)[:, 0], a


class DDEP(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.mu = nn.ModuleList([nn.Sequential(nn.Linear(d, D), nn.ReLU(), nn.Dropout(0.3)) for d in dims])
        self.sg = nn.ModuleList([nn.Sequential(nn.Linear(d, D), nn.ReLU(), nn.Linear(D, 1)) for d in dims])
        self.uni = nn.ModuleList([nn.Linear(D, 1) for _ in dims])
        self.fc = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D), nn.ReLU(), nn.Linear(D, 1))

    def forward(self, xs):
        mu = [f(x) for f, x in zip(self.mu, xs)]
        sig = torch.cat([nn.functional.softplus(g(x)) + 1e-4 for g, x in zip(self.sg, xs)], 1)
        w = (1 / sig) / (1 / sig).sum(1, keepdim=True)
        hf = sum(w[:, m:m + 1] * mu[m] for m in range(len(mu)))
        return self.fc(hf)[:, 0], (sig, w, [u(m_)[:, 0] for u, m_ in zip(self.uni, mu)])


def _sel(method, X):
    return X[1:] if method == "REDA-AV" else X


def train4(method, Xtr, y, lr, seed, dev):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = [torch.tensor(x, dtype=torch.float32, device=dev) for x in _sel(method, Xtr)]
    Y = torch.tensor(np.asarray(y), dtype=torch.float32, device=dev)
    dims = [x.shape[1] for x in X]
    model = (DDEP(dims) if method == "DDEP" else ReDA(dims)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WD)
    bce = nn.functional.binary_cross_entropy_with_logits
    n = len(Y)
    for _ in range(EPOCHS[method]):
        model.train()
        for b in np.array_split(rng.permutation(n), max(1, n // BS)):
            xb, yb = [x[b] for x in X], Y[b]
            s, aux = model(xb)
            loss = bce(s, yb)
            if method == "DDEP":
                sig, w, uni = aux
                eps = torch.stack([bce(u, yb, reduction="none") for u in uni], 1).detach()
                l_ali = ((sig - eps) ** 2).mean(0).sum()
                k = sig.shape[1]
                l_sor = sum(torch.relu((sig[:, m] - sig[:, j]) - BETA * (w[:, m] - w[:, j])).mean()
                            for m in range(k) for j in range(k) if m != j)
                l_uni = sum(bce(u, yb) for u in uni)  # trains the per-modality heads that define eps (Eq. 7)
                loss = loss + L1 * l_ali + L2 * l_sor + l_uni
            else:
                a = aux
                ent = -(a * torch.log(a + 1e-8)).sum(1).mean()
                loss = loss - LAM_H * ent
            opt.zero_grad()
            loss.backward()
            if method != "DDEP":
                nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
    return model


@torch.no_grad()
def score4(model, Xte, dev, method):
    model.eval()
    X = [torch.tensor(x, dtype=torch.float32, device=dev) for x in _sel(method, Xte)]
    return model(X)[0].cpu().numpy().astype(float)
