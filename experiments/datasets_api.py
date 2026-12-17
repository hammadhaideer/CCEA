"""Standardised loaders and evaluation interface (2026-11-25).

Every loader returns a UnitTable that keeps the dataset's own modalities and label meaning intact:
  unit, person (verified or declared identity key), group (independence unit used for folds), y, fold,
  duration, features {modality: (n, d) array}, meta {name: description}.
Evaluation: within-person W (duration-matched pairs inside a person; person-averaged = speaker-balanced),
pooled AUROC, and participant/group-cluster bootstrap within fold.

Rules enforced here:
- MDPE: development allow-list only (E11 loader); the 40 reserve people are never read.
- DOLOS: the 538-clip fit cohort only (cohort_manifest_v1.csv); sealed partitions are never read; nothing is derived from
  filenames (they encode the label); speaker keys are unverified name strings and are flagged as such.
- No loader prints labels or per-unit values.
"""
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import cerm_p1 as R  # MDPE loader (E11 allow-list)
import cqi_p1 as cq
import e11_at_b1 as e11


@dataclass
class UnitTable:
    dataset: str
    unit: np.ndarray
    person: np.ndarray
    group: np.ndarray
    y: np.ndarray
    fold: np.ndarray
    duration: np.ndarray
    features: dict
    meta: dict = field(default_factory=dict)

    def check(self):
        n = len(self.y)
        for k in ("unit", "person", "group", "fold", "duration"):
            if len(getattr(self, k)) != n:
                raise ValueError(f"{self.dataset}: {k} misaligned")
        for k, x in self.features.items():
            if x.shape[0] != n:
                raise ValueError(f"{self.dataset}: feature {k} misaligned")
        g_fold = {}
        for g, f in zip(self.group, self.fold):
            if g_fold.setdefault(g, f) != f:
                raise ValueError(f"{self.dataset}: independence group spans folds")
        if len(np.unique(self.unit)) != n:
            raise ValueError(f"{self.dataset}: duplicate units")
        return self

    def summary(self):
        persons = np.unique(self.person)
        both = sum(len(np.unique(self.y[self.person == p])) == 2 for p in persons)
        return dict(dataset=self.dataset, units=int(len(self.y)), persons=int(len(persons)), groups=int(len(np.unique(self.group))),
                    persons_with_both_labels=int(both), folds=np.bincount(self.fold.astype(int)).tolist(),
                    modalities={k: int(v.shape[1]) for k, v in self.features.items()}, meta=self.meta)


def load_mdpe(table, split, text_dir, labels):
    t = R.load(SimpleNamespace(table=Path(table), split=Path(split), text_dir=Path(text_dir), labels=Path(labels)))
    return UnitTable("MDPE-dev153", np.arange(len(t.y)), t.pid, t.pid, t.y, t.fold, t.duration,
                     {"text_baichuan": t.features["T_b"], "audio_wavlm": t.features["A"], "video_vit": t.features["V"]},
                     dict(label="assigned prepared false answer (self evaluation != 0); 9 of 21 per person",
                          identity="verified participant ID", question=t.qid, order=t.order, chars=t.chars,
                          reserve="40 people never read")).check()


def load_dolos_fit(root):
    """root = DOLOS data directory; features from the extracted-feature directory."""
    root = Path(root)
    man = list(csv.DictReader(open(root / "cohort_manifest_v1.csv", encoding="utf-8")))
    lab = {r["pid"]: r for r in csv.DictReader(open(root / "dolos_fit_labels_cues.csv", encoding="utf-8"))}
    fdir = root.parent / "pr_benchmark_20261115" / "dolos_fit_features"
    unit, person, group, y, fold, dur, ac = [], [], [], [], [], [], []
    for r in man:
        pid = r["pid"]
        if pid not in lab:
            raise ValueError("fit-cohort clip without label row")
        f = json.load(open(fdir / f"{pid}.json", encoding="utf-8"))
        unit.append(pid); group.append(r["source_group"]); fold.append(int(r["fold"]))
        person.append(lab[pid]["speaker"].strip().lower()); y.append(int(float(lab[pid]["y"])))
        dur.append(float(f["duration"])); ac.append(np.asarray(f["acoustic"], float))  # 65-d clip acoustic; pause/pitch are variable-length event lists
    return UnitTable("DOLOS-fit538", np.array(unit), np.array(person), np.array(group), np.array(y), np.array(fold),
                     np.array(dur), {"audio_acoustic65": np.stack(ac)},
                     dict(label="game-show statement truth/lie (release annotation)",
                          identity="UNVERIFIED name string (speaker key); folds are source-group-disjoint, not speaker-disjoint",
                          sealed="official sealed partitions never read", filenames="encode the label; never used")).check()


def evaluate(table, score, boot=2000, seed=20261132):
    """W (duration-matched within-person AUROC, person-averaged) and pooled AUROC with cluster bootstrap within fold."""
    pairs = e11.Pairs(table.person if table.person.dtype.kind in "iu" else np.unique(table.person, return_inverse=True)[1],
                      table.y, table.duration)
    shim = SimpleNamespace(pid=pairs_pid(table), fold=table.fold)
    M = cq.multiplicities(shim, np.arange(len(table.y)), boot, seed)
    c, k = cq.person_credit(pairs, score)
    Wd = cq.w_draws(c, k, M)
    from sklearn.metrics import roc_auc_score
    return dict(W=float(Wd[0]), W_90=[float(np.quantile(Wd[1:], .05)), float(np.quantile(Wd[1:], .95))],
                persons_contributing=int(np.sum(k > 0)), pooled_auroc=float(roc_auc_score(table.y, score)))


def pairs_pid(table):
    return table.person if table.person.dtype.kind in "iu" else np.unique(table.person, return_inverse=True)[1]
