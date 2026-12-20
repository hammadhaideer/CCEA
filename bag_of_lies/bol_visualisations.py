"""Bag-of-Lies visualisations: participant clustering of the frozen features, and occlusion maps of the
held-out video-only specialist (same features, folds and C grid as protocol 59). Run from a folder holding
bol_features.npz, bol_media_audit.csv, Annotations.csv, crops.npz (bol_face_crops.py) and clip/ (CLIP ViT-B/16):

    python bol_visualisations.py OUTPUT_DIR"""
import csv, sys, json
import numpy as np, torch, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from transformers import CLIPVisionModel

OUT = sys.argv[1]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'], 'font.size': 11, 'pdf.fonttype': 42})
z = np.load('bol_features.npz', allow_pickle=True)
keys = [str(k) for k in z['key']]
pid = np.array([int(k.split('/')[0][5:]) for k in keys])
assert 12 not in pid
lab = {}
for r in csv.DictReader(open('Annotations.csv', encoding='utf-8-sig')):
    p = r['video'].replace('\\', '/').split('/')
    lab[p[-3] + '/' + p[-2]] = int(float(r['truth']) == 0)          # 1 = deceptive
y = np.array([lab[k] for k in keys])
aud = {r['key']: r for r in csv.DictReader(open('bol_media_audit.csv', encoding='utf-8'))}
N = np.array([[float(aud[k]['dur_audio']), float(aud[k]['n_words'])] for k in keys])

# ---- participant clustering
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.9))
rng = np.random.default_rng(0)
cols = plt.cm.turbo(rng.permutation(np.linspace(0.02, 0.98, len(np.unique(pid)))))
cidx = {p: i for i, p in enumerate(np.unique(pid))}
shares = {}
for a, (name, key) in zip(ax, (('Text', 'T'), ('Voice', 'A'), ('Face', 'V'))):
    X = z[key].astype(float)
    X = (X - X.mean(0)) / np.where(X.std(0) > 1e-12, X.std(0), 1)
    between = sum(((X[pid == p].mean(0)) ** 2).sum() * (pid == p).sum() for p in np.unique(pid))
    shares[name] = between / (X ** 2).sum()
    E = TSNE(2, perplexity=15, init='pca', random_state=0).fit_transform(PCA(50, random_state=0).fit_transform(X))
    for p in np.unique(pid):
        m = pid == p
        a.scatter(E[m, 0], E[m, 1], s=9, color=cols[cidx[p]], linewidths=0)
    a.set_title(f'{name}: {100 * shares[name]:.0f}% between people', fontsize=13)
    a.set_xticks([]); a.set_yticks([])
fig.tight_layout(pad=0.4, w_pad=0.8)
fig.savefig(OUT + '/fig_identity.pdf'); fig.savefig('identity.png', dpi=200)
chance = len(np.unique(pid))
print('participants', chance, 'runs', len(keys), 'between-person share', {k: round(v, 3) for k, v in shares.items()})

# ---- held-out video specialist (protocol 59: five repetitions of participant-disjoint folds, same C grid)
X = np.hstack([N, z['V']]).astype(float)
assert np.isfinite(X).all()                                      # so no imputation is needed
def design(a):
    m, s = X[a].mean(0), X[a].std(0)
    return m, np.where(s > 1e-12, s, 1)
reps = []                                                        # (fold, models, held-out logits) per repetition
for r in range(5):
    order = np.random.default_rng(20261207 + r).permutation(np.unique(pid))
    fold = np.array([{p: i % 5 for i, p in enumerate(order)}[p] for p in pid])
    models, score = {}, np.zeros(len(y))
    for f in range(5):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        CS = (1e-4, 3e-4, 1e-3, 1e-2, 1e-1, 1.0)
        L = np.zeros(len(CS))
        for a, b in GroupKFold(3).split(tr, groups=pid[tr]):
            a, b = tr[a], tr[b]; m, s = design(a)
            for j, c in enumerate(CS):
                w = LogisticRegression(C=c, max_iter=5000).fit((X[a] - m) / s, y[a])
                L[j] += log_loss(y[b], w.predict_proba((X[b] - m) / s)[:, 1], labels=[0, 1])
        m, s = design(tr)
        w = LogisticRegression(C=CS[int(L.argmin())], max_iter=5000).fit((X[tr] - m) / s, y[tr])
        models[f] = (w, m, s); score[te] = w.decision_function((X[te] - m) / s)
    reps.append((fold, models, score))
W = [np.mean([roc_auc_score(y[pid == p], sc[pid == p]) for p in np.unique(pid) if 0 < y[pid == p].sum() < (pid == p).sum()])
     for _, _, sc in reps]
print('video-only held-out W per repetition', [round(float(x), 3) for x in W])

# ---- occlusion maps
torch.set_num_threads(4)
clip = CLIPVisionModel.from_pretrained('clip').eval()
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32); STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
def embed(ims):
    px = torch.from_numpy(((ims.astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2).copy())
    with torch.inference_mode():
        return torch.cat([clip(pixel_values=px[i:i + 48]).pooler_output for i in range(0, len(px), 48)]).numpy()
crops = np.load('crops.npz')
# each participant shown must contribute their first truthful and first deceptive recording
for p in sorted({int(k.split('/')[0][5:]) for k in crops.files}):
    ks = sorted([k for k, q in zip(keys, pid) if q == p], key=lambda k: int(k.split('_')[-1]))
    first = [[k for k in ks if lab[k] == c][0] for c in (0, 1)]
    assert sorted(k for k in crops.files if k.startswith(f'User_{p}/')) == sorted(first), first
users = []
for k in crops.files:
    u = k.split('/')[0]
    if u not in users: users.append(u)
P, S_, K = 48, 16, 4
pos = [(i, j) for i in range(0, 224 - P + 1, S_) for j in range(0, 224 - P + 1, S_)]
res = {}
for n, key in enumerate(crops.files):
    fr = crops[key]; i = keys.index(key)
    cls = embed(fr)
    V = np.concatenate([cls.mean(0), cls.std(0)])
    cos = float(V @ z['V'][i] / np.linalg.norm(V) / np.linalg.norm(z['V'][i]))
    assert cos > 0.999, (key, cos)
    occ = np.repeat(fr[K][None], len(pos), 0)
    for t, (a, b) in enumerate(pos):
        occ[t, a:a + P, b:b + P] = (MEAN * 255).astype(np.uint8)
    co = embed(occ)
    def f(c, fold, models):
        w, m, sd = models[fold[i]]
        return w.decision_function(((np.concatenate([N[i], c.mean(0), c.std(0)]) - m) / sd)[None])[0]
    delta = np.zeros(len(pos))                                   # original minus masked logit, mean of 5 models
    for fold, models, held_out in reps:
        base = f(cls, fold, models)
        assert abs(base - held_out[i]) < 0.05, (key, base, held_out[i])
        for t in range(len(pos)):
            c2 = cls.copy(); c2[K] = co[t]
            delta[t] += (base - f(c2, fold, models)) / len(reps)
    H = np.zeros((224, 224)); C = np.zeros((224, 224))
    for t, (a, b) in enumerate(pos):
        H[a:a + P, b:b + P] += delta[t]; C[a:a + P, b:b + P] += 1
    res[key] = (fr[K], H / np.maximum(C, 1), y[i])
    print('map', n + 1, key, 'cos', round(cos, 5), flush=True)
vmax = max(np.abs(r[1]).max() for r in res.values())
fig, ax = plt.subplots(4, len(users), figsize=(6.6, 6.7))
for c, u in enumerate(users):
    ks = sorted([k for k in res if k.split('/')[0] == u], key=lambda k: res[k][2])     # truthful first
    for r, k in enumerate(ks):
        im, H, _ = res[k]
        ax[2 * r, c].imshow(im); ax[2 * r + 1, c].imshow(im)
        h = ax[2 * r + 1, c].imshow(H, cmap='RdBu_r', vmin=-vmax, vmax=vmax, alpha=0.6)
    ax[0, c].set_title(f'Participant {c + 1}', fontsize=11)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
for r, t in enumerate(('Truthful', 'Occlusion map', 'Deceptive', 'Occlusion map')):
    ax[r, 0].set_ylabel(t, fontsize=11)
fig.subplots_adjust(left=0.05, right=0.89, top=0.96, bottom=0.01, wspace=0.04, hspace=0.04)
cb = fig.colorbar(h, cax=fig.add_axes([0.905, 0.2, 0.018, 0.6]))
cb.set_label('original minus masked logit', fontsize=10)
fig.savefig(OUT + '/fig_occlusion.pdf', dpi=300, bbox_inches='tight'); fig.savefig('occlusion.png', dpi=130)
print('max |change|', round(float(vmax), 4))
