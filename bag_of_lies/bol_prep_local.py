"""Bag-of-Lies local input reduction (I/O amendment to protocol 59 stage F; LABEL-FREE; written 2026-12-07 before any full
feature run). Reason: the laptop -> server upload runs at about 40 KB/s, so the 4K source videos (about 50 MB per run) cannot
be uploaded in reasonable time. bol_features.py uses only (i) the 16 kHz mono PCM that ffmpeg decodes from the audio stream, (ii) eight 224x224 face
crops from segment-midpoint frames, (iii) a 224x224 resize of image.jpg plus a hash of its bytes, (iv) Gaze.csv and EEG.csv.
This script computes exactly those inputs locally with the SAME code (frames() copied verbatim from bol_features.py, same
mediapipe 0.10.21 / opencv 4.11 / numpy 1.26.4 as the server) and writes them per run:
  audio.m4a (the source audio stream, stream-copied without re-encoding), prep.npz (frames uint8 8x224x224x3, n_face,
  image224 uint8, image_sha16, has_resized), Gaze.csv, EEG.csv (copied byte for byte).
Never opens Annotations.csv; User_12 is excluded at discovery (licence clause 3.4) and never decoded.
Equivalence with the raw-video path is checked on users already on the server (bol_prep_check.py) before use.
Usage: bol_prep_local.py SRC_FINALISED DST_ROOT [User_N ...]"""
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

EXCLUDE = {12}


def frames(path):  # verbatim from bol_features.py (protocol 59 stage F)
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_, nface = [], 0
    with mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as fd:
        for k in range(8):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * n / 8))
            ok, im = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            det = fd.process(rgb).detections
            if det:
                nface += 1
                b = max(det, key=lambda d: d.location_data.relative_bounding_box.width * d.location_data.relative_bounding_box.height)
                bb = b.location_data.relative_bounding_box
                cx, cy, s = (bb.xmin + bb.width / 2) * w, (bb.ymin + bb.height / 2) * h, 1.3 * max(bb.width * w, bb.height * h)
                x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
                rgb = rgb[y0:int(min(h, cy + s / 2)), x0:int(min(w, cx + s / 2))]
            out_.append(cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA))
    cap.release()
    return out_, nface


def prep_run(r, d):
    if d.exists():  # fresh destination per run: no stale sensor file can survive a rerun
        shutil.rmtree(d)
    d.mkdir(parents=True)
    vid = r / "video.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(vid), "-vn", "-c:a", "copy", str(d / "audio.m4a")],
                   check=True)  # bit-exact copy of the audio stream; the server decodes it with the frozen ffmpeg options
    fr, nface = frames(vid)
    img = r / "image.jpg"
    if img.exists():
        im = cv2.resize(cv2.cvtColor(cv2.imread(str(img)), cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
        ih = hashlib.sha256(img.read_bytes()).hexdigest()[:16]
    else:
        im, ih = np.zeros((0,), np.uint8), ""
    np.savez_compressed(d / "prep.npz", frames=np.stack(fr) if fr else np.zeros((0, 224, 224, 3), np.uint8), n_face=nface,
                        image224=im, image_sha16=ih, has_resized=(r / "resized_video.mp4").exists())
    for f in ("Gaze.csv", "EEG.csv"):
        if (r / f).exists():
            shutil.copyfile(r / f, d / f)


def manifest(src_user, dst_user):
    """MANIFEST.tsv: one line per source run (run name) and per prepared file (relative path, sha256). The server checks it
    before extraction and fails on any missing run or file, or a hash mismatch."""
    lines = []
    for r in sorted(src_user.glob("run_*"), key=lambda p: int(p.name.split("_")[1])):
        lines.append("\t".join(("RUN", r.name, str(int((r / "video.mp4").exists())))))
    for f in sorted(dst_user.rglob("*")):
        if f.is_file() and f.name not in ("MANIFEST.tsv", "PREP_DONE"):
            lines.append("\t".join(("FILE", f.relative_to(dst_user).as_posix(), hashlib.sha256(f.read_bytes()).hexdigest())))
    (dst_user / "MANIFEST.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    """DST_ROOT must be PREP_ROOT/Finalised (the server reads PREP_ROOT/Finalised/User_*/run_*). --manifest-only writes the
    manifest of an existing prepared user without re-preparing."""
    args = [a for a in sys.argv[1:] if a != "--manifest-only"]
    only = "--manifest-only" in sys.argv
    src, dst = Path(args[0]), Path(args[1])
    assert dst.name == "Finalised", "DST_ROOT must end in /Finalised"
    users = args[2:] or sorted(p.name for p in src.glob("User_*"))
    for u in users:
        if int(u.split("_")[1]) in EXCLUDE:
            continue
        ud = src / u
        if any(ud.rglob("*.downloading")):
            print("SKIP incomplete", u, flush=True)
            continue
        if not only:
            for r in sorted(ud.glob("run_*"), key=lambda p: int(p.name.split("_")[1])):
                prep_run(r, dst / u / r.name)
        manifest(ud, dst / u)
        (dst / u / "PREP_DONE").write_text("ok")
        print("PREP_DONE", u, flush=True)


if __name__ == "__main__":
    main()
