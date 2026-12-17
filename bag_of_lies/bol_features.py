"""Bag-of-Lies (Gupta et al., CVPRW 2019) per-run representations, matched to the DOLOS/MDPE definitions (protocol 59, stage F).
LABEL-FREE: never opens Annotations.csv or any label field; runs are found by walking Finalised/User_*/run_*.
User_12 is EXCLUDED at discovery (never decoded), as licence clause 3.4 requires.
Per run:
  A  WavLM-Base+ (torchaudio, local checkpoint), equal-weight mean of 12 layers, mean+SD over time (1,536)       [as DOLOS]
  V  CLIP ViT-B/16 vision, 8 segment-midpoint frames, largest MediaPipe face x1.3 -> 224 crop, CLS mean+SD (1,536) [as DOLOS]
  T  CLIP ViT-B/16 text tower on the Whisper medium.en transcript (512)                                         [as DOLOS]
  S  CLIP ViT-B/16 image embedding of the run's stimulus image.jpg (512): used ONLY to group runs by stimulus
  G  gaze (GazePoint export): mean and SD of FPOGX, FPOGY, FPOGD, BPOGX, BPOGY, LPD, RPD over valid samples, plus
     fixation-valid and pupil-valid fractions (16)
  E  EEG (Emotiv; the 13 channels present in the export, AF3 absent): log Welch band power theta 4-8, alpha 8-13, beta 13-30 Hz per channel (39), plus
     sampling rate, row count and mean contact quality as audit columns (not model inputs)
Also writes transcripts (jsonl) with word timestamps and no-speech probabilities for the ASR audit.
Outputs stay on the compute server (mode 0700). Usage: bol_features.py BOL_ROOT WAVLM_PTH CLIP_DIR WHISPER_PT OUT_DIR"""
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torchaudio
import whisper
from scipy.signal import welch
from transformers import CLIPModel, CLIPTokenizer

EXCLUDE = {12}  # user numbers, matched after integer parsing (User_12 and any alias such as User_012)
CH = ["F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]  # AF3 absent from the export
BANDS = ((4, 8), (8, 13), (13, 30))
GZ = ["FPOGX", "FPOGY", "FPOGD", "BPOGX", "BPOGY", "LPD", "RPD"]
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def runs(root):
    out = []
    for u in sorted((root / "Finalised").glob("User_*"), key=lambda p: int(p.name.split("_")[1])):
        if int(u.name.split("_")[1]) in EXCLUDE:
            continue
        for r in sorted(u.glob("run_*"), key=lambda p: int(p.name.split("_")[1])):
            out.append((f"{u.name}/{r.name}", r))
    assert not any(int(k.split("/")[0].split("_")[1]) in EXCLUDE for k, _ in out)
    return out


def frames(path):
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


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def gaze(path):
    if not path.exists():
        return np.full(16, np.nan), 0
    rows = list(csv.DictReader(open(path, encoding="utf-8", errors="replace")))
    if not rows:
        return np.full(16, np.nan), 0
    M = np.array([[num(r.get(c)) for c in GZ + ["FPOGV", "LPV", "RPV"]] for r in rows])
    fv, pv = M[:, 7] == 1, (M[:, 8] == 1) & (M[:, 9] == 1)
    f = []
    for j, c in enumerate(GZ):
        ok = (pv if c in ("LPD", "RPD") else fv) & np.isfinite(M[:, j])
        x = M[ok, j]
        f += [x.mean(), x.std()] if len(x) > 1 else [np.nan, np.nan]
    return np.array(f + [fv.mean(), pv.mean()]), len(rows)


def eeg(path):
    if not path.exists():
        return np.full(39, np.nan), dict(fs=np.nan, rows=0, quality=np.nan)
    rows = list(csv.reader(open(path, encoding="utf-8", errors="replace")))
    if len(rows) < 3:
        return np.full(39, np.nan), dict(fs=np.nan, rows=max(0, len(rows) - 1), quality=np.nan)
    head = [h.strip() for h in rows[0]]
    body = rows[1:]
    idx = {c: next((j for j, h in enumerate(head) if h.startswith(c + " ") and "Value" in h), None) for c in CH}
    qix = [j for j, h in enumerate(head) if "Quality" in h]
    ts = []
    for r in body:
        try:
            ts.append(np.datetime64(r[0].strip()))
        except Exception:
            ts.append(None)
    good = [t for t in ts if t is not None]
    fs = (len(good) - 1) / ((good[-1] - good[0]) / np.timedelta64(1, "s")) if len(good) > 2 and good[-1] > good[0] else 128.0
    f = []
    for c in CH:
        j = idx[c]
        x = np.array([num(r[j]) if j is not None and j < len(r) else np.nan for r in body])
        x = x[np.isfinite(x)]
        if len(x) < 2 * int(fs):
            f += [np.nan] * 3
            continue
        fr, p = welch(x - x.mean(), fs=fs, nperseg=min(len(x), int(2 * fs)))
        f += [np.log(p[(fr >= a) & (fr < b)].mean() + 1e-12) for a, b in BANDS]
    qv = [num(r[j]) for r in body[:: max(1, len(body) // 200)] for j in qix if j < len(r)]
    q = float(np.nanmean(qv)) if qv and np.isfinite(qv).any() else np.nan
    return np.array(f), dict(fs=float(fs), rows=len(body), quality=float(q))


@torch.inference_mode()
def main():
    root, wck, ck, wpt, out = sys.argv[1:6]
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    dev = "cuda"
    wl = torchaudio.models.wavlm_base()
    sd = torch.load(wck, map_location="cpu")
    wl.load_state_dict(sd.get("model", sd) if isinstance(sd, dict) else sd)
    wl = wl.eval().to(dev)
    clip = CLIPModel.from_pretrained(ck).eval().to(dev)
    tok = CLIPTokenizer.from_pretrained(ck)
    asr = whisper.load_model(wpt, device=dev)
    R = runs(root)
    print("runs", len(R), "participants", len({k.split("/")[0] for k, _ in R}), flush=True)
    K, T, A, V, S, G, E, AUD = [], [], [], [], [], [], [], []
    tf = open(out / "transcripts.jsonl", "w", encoding="utf-8")
    for i, (key, d) in enumerate(R):
        vid = d / "video.mp4"
        raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(vid), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
        wav = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
        hs, _ = wl.extract_features(torch.from_numpy(wav)[None].to(dev))
        h = torch.stack(hs).mean(0)[0]
        A.append(torch.cat([h.mean(0), h.std(0)]).cpu().numpy())
        res = asr.transcribe(wav, language="en", temperature=0.0, beam_size=5, condition_on_previous_text=False,
                             word_timestamps=True, fp16=True)
        text = res["text"].strip()
        tf.write(json.dumps(dict(key=key, text=text, no_speech=[round(s["no_speech_prob"], 3) for s in res["segments"]],
                                 avg_logprob=[round(s["avg_logprob"], 3) for s in res["segments"]],
                                 words=[dict(w=w["word"], s=round(w["start"], 2), e=round(w["end"], 2),
                                             p=round(w.get("probability", 0), 3)) for s in res["segments"] for w in s.get("words", [])]),
                            ensure_ascii=False) + "\n")
        ti = tok([text or "."], padding=True, truncation=True, max_length=77, return_tensors="pt").to(dev)
        T.append(clip.get_text_features(**ti)[0].cpu().numpy())
        fr, nface = frames(vid)
        px = torch.from_numpy(((np.stack(fr).astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2)).to(dev)
        cls = clip.vision_model(pixel_values=px).pooler_output
        V.append(torch.cat([cls.mean(0), cls.std(0, unbiased=False)]).cpu().numpy())
        img = d / "image.jpg"
        if img.exists():
            im = cv2.resize(cv2.cvtColor(cv2.imread(str(img)), cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
            pi = torch.from_numpy(((im.astype(np.float32)[None] / 255 - MEAN) / STD).transpose(0, 3, 1, 2)).to(dev)
            S.append(clip.get_image_features(pixel_values=pi)[0].cpu().numpy())
            ih = hashlib.sha256(img.read_bytes()).hexdigest()[:16]
        else:
            S.append(np.full(512, np.nan, np.float32))
            ih = ""
        g, ng = gaze(d / "Gaze.csv")
        e, ei = eeg(d / "EEG.csv")
        G.append(g)
        E.append(e)
        K.append(key)
        AUD.append(dict(key=key, dur_audio=len(wav) / 16000, n_frames=len(fr), n_face=nface, gaze_rows=ng, eeg_rows=ei["rows"],
                        eeg_fs=ei["fs"], eeg_quality=ei["quality"], image_sha16=ih, n_words=len(text.split()),
                        has_resized=(d / "resized_video.mp4").exists()))
        if i % 25 == 0:
            print(i, key, flush=True)
    tf.close()
    np.savez(out / "bol_features.npz", key=np.array(K), T=np.stack(T), A=np.stack(A), V=np.stack(V), S=np.stack(S),
             G=np.stack(G), E=np.stack(E))
    with open(out / "bol_media_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(AUD[0]))
        w.writeheader()
        w.writerows(AUD)
    os.chmod(out / "bol_features.npz", 0o600)
    print("BOL FEATURES DONE", len(K), flush=True)


if __name__ == "__main__":
    main()
