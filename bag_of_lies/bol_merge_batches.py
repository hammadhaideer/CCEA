"""Merge Bag-of-Lies feature batches (batched-extraction amendment, DECISIONS 2026-12-07 23:40). LABEL-FREE.
Each batch directory holds bol_features.npz, transcripts.jsonl and bol_media_audit.csv from bol_features_prep.py.
Checks: no run key twice; no User_12 key; merged key set equals the union of RUN lines of every MANIFEST.tsv under the given
prep roots (with prep.npz present); identical array widths. Writes the same three files into OUT_DIR (the P59 FEATURES_DIR).
Usage: bol_merge_batches.py OUT_DIR --prep PREP_ROOT [PREP_ROOT ...] --batches BATCH_DIR [BATCH_DIR ...]"""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


def main():
    a = sys.argv[1:]
    out = Path(a[0])
    prep = [Path(p) for p in a[a.index("--prep") + 1:a.index("--batches")]]
    bat = [Path(p) for p in a[a.index("--batches") + 1:]]
    expected = set()
    for r in prep:
        for u in sorted((r / "Finalised").glob("User_*")):
            for ln in (u / "MANIFEST.tsv").read_text(encoding="utf-8").splitlines():
                k, name, _ = ln.split("\t")
                if k == "RUN" and (u / name / "prep.npz").exists():
                    expected.add(f"{u.name}/{name}")
    parts = [np.load(b / "bol_features.npz") for b in bat]
    keys = np.concatenate([p["key"] for p in parts])
    assert len(keys) == len(set(keys)), "duplicate run keys across batches"
    assert not any(k.startswith("User_12/") for k in keys), "User_12 present"
    assert set(keys) == expected, ("key set differs from manifests", sorted(set(keys) ^ expected)[:5])
    order = np.argsort(keys, kind="stable")
    merged = {"key": keys[order]}
    for f in ("T", "A", "V", "S", "G", "E"):
        merged[f] = np.concatenate([p[f] for p in parts])[order]
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    np.savez(out / "bol_features.npz", **merged)
    os.chmod(out / "bol_features.npz", 0o600)
    with open(out / "transcripts.jsonl", "w", encoding="utf-8") as fo:
        for b in bat:
            fo.write((b / "transcripts.jsonl").read_text(encoding="utf-8"))
    rows = []
    for b in bat:
        with open(b / "bol_media_audit.csv", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    with open(out / "bol_media_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["key"]))
    info = dict(runs=int(len(keys)), users=len({k.split("/")[0] for k in keys}), batches=[str(b) for b in bat],
                sha256={n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ("bol_features.npz", "transcripts.jsonl", "bol_media_audit.csv")})
    json.dump(info, open(out / "merge_info.json", "w"), indent=1)
    print("MERGE DONE", info["runs"], info["users"], flush=True)


if __name__ == "__main__":
    main()
