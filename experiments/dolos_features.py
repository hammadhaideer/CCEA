"""DOLOS fit cohort (538 clips): per-clip representations matched to the MDPE definitions where possible (protocol 30).
  A: WavLM-Base+ (torchaudio, local checkpoint), equal-weight mean of the 12 transformer layers, mean+SD over time (1,536)
  V: CLIP ViT-B/16 (local checkpoint), 8 segment-midpoint frames, largest MediaPipe face with 1.3 margin -> 224 crop
     (full frame if no face), post-LN CLS (768) mean+SD over frames (1,536). (MDPE V: released ViT mean+SD at 2 fps.)
  T: CLIP ViT-B/16 text tower (512, projected) on the local Whisper medium.en transcript (77 tokens).
     (MDPE T: Baichuan-13B; no English 13B model is available locally -> substitution disclosed.)
Label-free: never reads labels or label-bearing filename tokens; opens media via fit_index_nolabel.csv. Output stays on the compute server.
Usage: dolos_features.py ROOT VIDEO_DIR TRANSCRIPTS WAVLM_PTH CLIP_DIR OUT_NPZ"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torchaudio
from transformers import CLIPModel, CLIPTokenizer

root, vdir, tr_path, wck, ck, out = sys.argv[1:7]
root = Path(root)
man = list(csv.DictReader(open(root / "cohort_manifest_v1.csv", encoding="utf-8")))
idx = {r["pid"]: r["filename"] for r in csv.DictReader(open(root / "fit_index_nolabel.csv", encoding="utf-8"))}
files = {p.name: p for p in Path(vdir).rglob("*.mp4")}
text = {}
for line in open(tr_path, encoding="utf-8"):
    r = json.loads(line)
    text[r["pid"]] = r["text"]
dev = "cuda"
wl = torchaudio.models.wavlm_base()
sd = torch.load(wck, map_location="cpu")
wl.load_state_dict(sd.get("model", sd) if isinstance(sd, dict) else sd)
wl = wl.eval().to(dev)
clip = CLIPModel.from_pretrained(ck).eval().to(dev)
tok = CLIPTokenizer.from_pretrained(ck)
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def frames(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_ = []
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
                b = max(det, key=lambda d: d.location_data.relative_bounding_box.width * d.location_data.relative_bounding_box.height)
                bb = b.location_data.relative_bounding_box
                cx, cy, s = (bb.xmin + bb.width / 2) * w, (bb.ymin + bb.height / 2) * h, 1.3 * max(bb.width * w, bb.height * h)
                x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
                rgb = rgb[y0:int(min(h, cy + s / 2)), x0:int(min(w, cx + s / 2))]
            out_.append(cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA))
    cap.release()
    return out_


@torch.inference_mode()
def main():
    P, T, A, V, nface = [], [], [], [], []
    for k, r in enumerate(man):
        pid = r["pid"]
        src = files[idx[pid]]
        raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
        x = torch.from_numpy(np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0)[None].to(dev)
        hs, _ = wl.extract_features(x)
        h = torch.stack(hs).mean(0)[0]
        A.append(torch.cat([h.mean(0), h.std(0)]).cpu().numpy())
        fr = frames(src)
        nface.append(len(fr))
        px = torch.from_numpy(((np.stack(fr).astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2)).to(dev)
        cls = clip.vision_model(pixel_values=px).pooler_output
        V.append(torch.cat([cls.mean(0), cls.std(0, unbiased=False)]).cpu().numpy())
        ti = tok([text[pid]], padding=True, truncation=True, max_length=77, return_tensors="pt").to(dev)
        T.append(clip.get_text_features(**ti)[0].cpu().numpy())
        P.append(pid)
        if k % 50 == 0:
            print(k, flush=True)
    np.savez(out, pid=np.array(P), T=np.stack(T), A=np.stack(A), V=np.stack(V), n_frames=np.array(nface))
    print("DOLOS FEATURES DONE", len(P), "min frames", min(nface), flush=True)


main()
