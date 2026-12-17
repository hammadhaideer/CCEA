"""Label-blind audit of the Bag-of-Lies feature extraction (protocol 59, stage A). Reads ONLY bol_media_audit.csv and
transcripts.jsonl (no Annotations.csv, no labels). Prints aggregates only: run/participant counts, runs per participant,
duration, face-detection coverage, gaze and EEG coverage, stimulus-image repetition, ASR quality.
Usage: bol_audit_summary.py FEATURE_DIR OUT_MD"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
A = list(csv.DictReader(open(d / "bol_media_audit.csv", encoding="utf-8")))
T = [json.loads(x) for x in open(d / "transcripts.jsonl", encoding="utf-8")]
assert not any(r["key"].startswith("User_12/") for r in A), "User_12 must be excluded"
f = lambda k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in A])  # noqa: E731
q = lambda x: "min {:.1f} / median {:.1f} / max {:.1f}".format(*np.nanquantile(x, [0, .5, 1]))  # noqa: E731
pid = [r["key"].split("/")[0] for r in A]
per = Counter(pid)
dur, nf, nface = f("dur_audio"), f("n_frames"), f("n_face")
gz, er, efs, eq = f("gaze_rows"), f("eeg_rows"), f("eeg_fs"), f("eeg_quality")
img = Counter(r["image_sha16"] for r in A if r["image_sha16"])
eeg_ok = er >= 2 * 128
eeg_p = {p for p, ok in zip(pid, eeg_ok) if ok}
nw = f("n_words")
ns = np.array([np.mean(t["no_speech"]) if t["no_speech"] else 1.0 for t in T])
lp = np.array([np.mean(t["avg_logprob"]) if t["avg_logprob"] else np.nan for t in T])
out = [
    "# Bag-of-Lies label-blind audit (aggregates only)", "",
    f"- Runs: {len(A)}; participants: {len(per)} (User_12 excluded and asserted absent)",
    f"- Runs per participant: {q(np.array(list(per.values()), float))}",
    f"- Audio duration (s): {q(dur)}",
    f"- Sampled frames per run: {q(nf)}; runs with a face in all sampled frames: {int((nface == nf).sum())}; "
    f"runs with no face: {int((nface == 0).sum())}",
    f"- Gaze rows per run: {q(gz)}; runs without gaze: {int((gz == 0).sum())}",
    f"- EEG: runs with >= 2 s of EEG: {int(eeg_ok.sum())} from {len(eeg_p)} participants; sampling rate {q(efs)} Hz; "
    f"mean contact quality {q(eq)}",
    f"- Stimulus images: {len(img)} distinct; runs per image: {q(np.array(list(img.values()), float))}; "
    f"images used by >1 run: {sum(v > 1 for v in img.values())}",
    f"- ASR words per run: {q(nw)}; runs with 0 words: {int((nw == 0).sum())}; mean no-speech prob {q(ns)}; "
    f"mean avg log-prob {q(lp)}",
    f"- resized_video present: {sum(r['has_resized'] == 'True' for r in A)} runs",
]
Path(sys.argv[2]).write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
