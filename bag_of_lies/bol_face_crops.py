"""Face crops of selected Bag-of-Lies recordings, cut exactly as for the video features.

Selects, among the participants whose videos are present, the first four (by number) with both a
truthful and a deceptive recording, takes the first recording of each kind and writes crops.npz for bol_visualisations.py. The crops show participants: keep them under the
dataset agreement and do not redistribute them.

    python bol_face_crops.py BAG_OF_LIES_DIR

The maps in the supplement were made from a partial copy of the videos (participants 0, 1, 2, 10).
"""
import csv
import sys
from pathlib import Path

import numpy as np

import bol_features as B

root = Path(sys.argv[1])
label = {}
for r in csv.DictReader(open(root / "Annotations.csv", encoding="utf-8-sig")):
    p = r["video"].replace("\\", "/").split("/")
    label[p[-3] + "/" + p[-2]] = int(r["truth"])
runs = dict(B.runs(root))
users = sorted({k.split("/")[0] for k in runs}, key=lambda u: int(u[5:]))
selected = []
for u in users:
    ks = sorted([k for k in runs if k.startswith(u + "/") and k in label], key=lambda k: int(k.split("_")[-1]))
    truth = [k for k in ks if label[k] == 1]
    lie = [k for k in ks if label[k] == 0]
    if truth and lie:
        selected += [truth[0], lie[0]]
    if len(selected) >= 8:
        break
np.savez_compressed("crops.npz", **{k: np.stack(B.frames(runs[k] / "video.mp4")[0]) for k in selected})
print(selected)
