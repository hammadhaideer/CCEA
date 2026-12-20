"""Run CCEA on your own features, or on built-in synthetic data.

    python run_ccea.py --demo                  # synthetic data, reduced settings grid
    python run_ccea.py my_data.npz             # your data, full settings grid
    python run_ccea.py my_data.npz --fast      # your data, reduced grid (for a first check)

my_data.npz holds one row per answer:
    y       labels, 1 = deceptive, 0 = truthful
    pid     participant number
    text    features, shape (answers, d_text)
    audio   features, shape (answers, d_audio)
    video   features, shape (answers, d_video)
    nuis    optional properties that must not count as evidence (length, question, ...)
    fold    optional outer fold per answer; a participant must stay in one fold (default: 5 folds by participant)

The CCEA estimator is imported unchanged from p54_ccea.py. This wrapper uses scikit-learn for the joint model and
specialists, so it is for new data; the manuscript's numbers come from the scripts listed in README.md.
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))
import p54_ccea as ccea  # noqa: E402
from p54_isr import logloss, person_w  # noqa: E402

CS = (1e-4, 3e-4, 1e-3, 1e-2, 1e-1, 1.0)


def demo_data():
    """60 people, 21 answers each; the audio block carries within-person evidence along an identity direction."""
    rng = np.random.default_rng(0)
    P, Q, K = 60, 21, 9
    pid = np.repeat(np.arange(P), Q)
    y = np.concatenate([rng.permutation(np.r_[np.ones(K), np.zeros(Q - K)]) for _ in range(P)]).astype(int)
    d = {"y": y, "pid": pid, "nuis": rng.normal(size=(P * Q, 3)), "text": rng.normal(size=(P * Q, 30)),
         "audio": rng.normal(size=(P * Q, 20)), "video": rng.normal(size=(P * Q, 20))}
    d["text"][:, 0] += .5 * y
    u = rng.normal(size=20)
    u /= np.linalg.norm(u)
    d["audio"] += np.outer(np.repeat(rng.normal(scale=6.0, size=P), Q), u) + np.outer(.9 * y, u)
    return d


class Harness:
    """Participant-disjoint folds, training-only scaling and inner-fold choice of the regularisation strength."""

    def __init__(self, t):
        self.t = t

    def fold_splits(self, t):
        for f in np.unique(t.fold):
            tr, te = np.flatnonzero(t.fold != f), np.flatnonzero(t.fold == f)
            yield int(f), [(tr[a], tr[b]) for a, b in GroupKFold(3).split(tr, groups=t.pid[tr])], (tr, te)

    def design(self, t, blocks, a, b):
        x = np.hstack([t.features[k] for k in blocks])
        xa, xb = x[a], x[b]
        med = np.nan_to_num(np.nanmedian(xa, 0))
        xa, xb = np.where(np.isnan(xa), med, xa), np.where(np.isnan(xb), med, xb)
        m, s = xa.mean(0), xa.std(0) + 1e-12
        return (xa - m) / s, (xb - m) / s

    def fit_logits(self, xa, ya, xb, c):
        return LogisticRegression(C=c, max_iter=5000).fit(xa, ya).decision_function(xb)

    def fit_arm_fold(self, t, blocks, inner, outer):
        loss, oof = np.zeros(len(CS)), np.full((len(CS), len(t.y)), np.nan)
        for a, b in inner:
            xa, xb = self.design(t, blocks, a, b)
            for j, c in enumerate(CS):
                z = self.fit_logits(xa, t.y[a], xb, c)
                oof[j, b] = z
                loss[j] += logloss(t.y[b], z)
        j = int(np.argmin(loss))
        xa, xb = self.design(t, blocks, *outer)
        return self.fit_logits(xa, t.y[outer[0]], xb, CS[j]), oof[j, outer[0]], CS[j]


def main():
    ap = argparse.ArgumentParser(description="Run CCEA on your own features or on synthetic data.")
    ap.add_argument("data", nargs="?", help="npz file (see the top of this script)")
    ap.add_argument("--demo", action="store_true", help="use built-in synthetic data")
    ap.add_argument("--fast", action="store_true", help="reduced settings grid")
    ap.add_argument("--out", help="save the scores to this npz file")
    a = ap.parse_args()
    if a.demo == bool(a.data):
        ap.error("give either a data file or --demo")
    d = demo_data() if a.demo else dict(np.load(a.data, allow_pickle=False))
    y, pid = d["y"].astype(int), d["pid"].astype(int)
    if "fold" in d:
        fold = d["fold"].astype(int)
    else:
        fold = np.zeros(len(y), int)
        for f, (_, te) in enumerate(GroupKFold(5).split(y, groups=pid)):
            fold[te] = f
    assert all(len(np.unique(fold[pid == p])) == 1 for p in np.unique(pid)), "a participant is in two folds"
    feats = {"N": d.get("nuis", np.zeros((len(y), 1))), "T_b": d["text"], "A": d["audio"], "V": d["video"]}
    t = SimpleNamespace(y=y, pid=pid, fold=fold, features={k: np.asarray(v, float) for k, v in feats.items()})
    if a.demo or a.fast:
        ccea.CR, ccea.GT, ccea.GAV, ccea.GI = (1e-4, 1e-2), (0.0,), (0.0, 1.0), (0.0, 1.0)
    scores, _ = ccea.run(t, Harness(t))
    print("\n%-22s %8s %8s   (0-100 scale)" % ("score", "W", "AUROC"))
    for name, label in (("C2", "joint estimation only"), ("STACK", "joint + specialists"), ("CCEA", "CCEA")):
        s = scores[name]
        print("%-22s %8.1f %8.1f" % (label, 100 * person_w(pid, y, s).mean(), 100 * roc_auc_score(y, s)))
    if a.out:
        np.savez(a.out, **{k.replace("-", "_"): v for k, v in scores.items()})


if __name__ == "__main__":
    main()
