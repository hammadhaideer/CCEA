"""bol_features.py (protocol 59 stage F) on inputs reduced locally by bol_prep_local.py (I/O amendment 2026-12-07; LABEL-FREE).
Identical models, settings, feature definitions and outputs; only the media inputs differ:
  audio   audio.m4a (stream copy of the source audio, no re-encoding) decoded with the frozen ffmpeg options
  frames  the eight 224x224 face crops in prep.npz (computed by the verbatim frames() with the server's library versions)
  image   image224 and image_sha16 from prep.npz;  gaze / EEG: the copied CSVs (bol_features.gaze / .eeg).
--check RAW_ROOT: also recompute A, V, S from the raw videos for every run present under RAW_ROOT and report max abs
differences (equivalence check before use), without writing features.
Usage: bol_features_prep.py PREP_ROOT WAVLM_PTH CLIP_DIR WHISPER_PT OUT_DIR [--check RAW_ROOT]"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio
import whisper
from transformers import CLIPModel, CLIPTokenizer

import bol_features as BF


def pcm(path, _unused=None):  # the frozen bol_features.py decode, applied to video.mp4 or to the stream-copied audio.m4a
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0


def verify_manifests(root):
    """Every User_* under PREP_ROOT/Finalised (User_12 never present) must carry PREP_DONE and MANIFEST.tsv; every listed run
    must exist with prep.npz and audio.m4a; every listed file must exist with the listed sha256. Fails on any mismatch."""
    import hashlib
    users = sorted((root / "Finalised").glob("User_*"))
    assert users and not any(int(u.name.split("_")[1]) in BF.EXCLUDE for u in users)
    for u in users:
        assert (u / "PREP_DONE").exists() and (u / "MANIFEST.tsv").exists(), (u.name, "not prepared")
        for line in (u / "MANIFEST.tsv").read_text(encoding="utf-8").splitlines():
            kind, name, val = line.split("\t")
            if kind == "RUN":
                assert (u / name / "prep.npz").exists() and (u / name / "audio.m4a").exists(), (u.name, name, "run missing")
            else:
                assert hashlib.sha256((u / name).read_bytes()).hexdigest() == val, (u.name, name, "hash mismatch")
        runs = {p.name for p in u.glob("run_*")}
        listed = {ln.split("\t")[1] for ln in (u / "MANIFEST.tsv").read_text(encoding="utf-8").splitlines() if ln.startswith("RUN")}
        assert runs == listed, (u.name, "run set differs from manifest")
    print("MANIFESTS OK", len(users), flush=True)


@torch.inference_mode()
def main():
    root, wck, ck, wpt, out = sys.argv[1:6]
    check = Path(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[6] == "--check" else None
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

    def a_feat(wav):
        hs, _ = wl.extract_features(torch.from_numpy(wav)[None].to(dev))
        h = torch.stack(hs).mean(0)[0]
        return torch.cat([h.mean(0), h.std(0)]).cpu().numpy()

    def v_feat(fr):
        px = torch.from_numpy(((np.stack(fr).astype(np.float32) / 255 - BF.MEAN) / BF.STD).transpose(0, 3, 1, 2)).to(dev)
        cls = clip.vision_model(pixel_values=px).pooler_output
        return torch.cat([cls.mean(0), cls.std(0, unbiased=False)]).cpu().numpy()

    def s_feat(im):
        pi = torch.from_numpy(((im.astype(np.float32)[None] / 255 - BF.MEAN) / BF.STD).transpose(0, 3, 1, 2)).to(dev)
        return clip.get_image_features(pixel_values=pi)[0].cpu().numpy()

    verify_manifests(root)
    R = [(k, d) for k, d in BF.runs(root)]
    missing = [k for k, d in R if not (d / "prep.npz").exists()]
    assert not missing, ("runs without prep.npz", missing[:5])
    print("runs", len(R), "participants", len({k.split("/")[0] for k, _ in R}), flush=True)
    if check is not None:
        # PASS rule, declared before the check is run (2026-12-07, after independent review 20261207-132549): for EVERY prepared run
        # of every user whose raw videos are on the server, decoded PCM, the eight crops, n_face, A, V, S, G, E and the image
        # hash must be EXACTLY equal (max abs difference 0). Identical PCM makes the Whisper input and hence T identical.
        import hashlib
        import cv2
        diffs, fails = [], []
        users = sorted({k.split("/")[0] for k, _ in R if (check / "Finalised" / k / "video.mp4").exists()})
        for key, d in R:
            if key.split("/")[0] not in users:
                continue
            rd = check / "Finalised" / key
            z = np.load(d / "prep.npz")
            wa, wb = pcm(d / "audio.m4a"), pcm(rd / "video.mp4")
            frb, nfb = BF.frames(rd / "video.mp4")
            has_img = (rd / "image.jpg").exists()
            row = dict(key=key, pcm_len=[len(wa), len(wb)], pcm_equal=bool(len(wa) == len(wb) and np.array_equal(wa, wb)),
                       frames_equal=bool(len(frb) == len(z["frames"]) and (len(frb) == 0 or np.array_equal(z["frames"], np.stack(frb)))),
                       n_face=[int(z["n_face"]), nfb], A=float(np.abs(a_feat(wa) - a_feat(wb)).max()),
                       V=float(np.abs(v_feat(list(z["frames"])) - v_feat(frb)).max()) if len(frb) else 0.0,
                       image_present=[bool(z["image224"].size), has_img],
                       image_sha_equal=str(z["image_sha16"]) == (hashlib.sha256((rd / "image.jpg").read_bytes()).hexdigest()[:16] if has_img else ""))
            if has_img and z["image224"].size:
                im = cv2.resize(cv2.cvtColor(cv2.imread(str(rd / "image.jpg")), cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
                row["S"] = float(np.abs(s_feat(z["image224"]) - s_feat(im)).max())
            ga, gb = BF.gaze(d / "Gaze.csv"), BF.gaze(rd / "Gaze.csv")
            ea, eb = BF.eeg(d / "EEG.csv"), BF.eeg(rd / "EEG.csv")
            row["G_equal"] = bool(np.array_equal(ga[0], gb[0], equal_nan=True) and ga[1] == gb[1])
            row["E_equal"] = bool(np.array_equal(ea[0], eb[0], equal_nan=True) and json.dumps(ea[1]) == json.dumps(eb[1]))
            ok = (row["pcm_equal"] and row["frames_equal"] and row["n_face"][0] == row["n_face"][1] and row["A"] == 0.0
                  and row["V"] == 0.0 and row.get("S", 0.0) == 0.0 and row["image_present"][0] == row["image_present"][1]
                  and row["image_sha_equal"] and row["G_equal"] and row["E_equal"])
            row["PASS"] = bool(ok)
            if not ok:
                fails.append(key)
            diffs.append(row)
            print(json.dumps(row), flush=True)
        json.dump(dict(users=users, runs=len(diffs), fails=fails, rows=diffs), open(out / "prep_equivalence.json", "w"), indent=1)
        print("CHECK DONE users", len(users), "runs", len(diffs), "fails", len(fails), "ALL_PASS" if diffs and not fails else "NOT_PASSED",
              flush=True)
        return
    asr = whisper.load_model(wpt, device=dev)
    K, T, A, V, S, G, E, AUD = [], [], [], [], [], [], [], []
    tf = open(out / "transcripts.jsonl", "w", encoding="utf-8")
    for i, (key, d) in enumerate(R):
        z = np.load(d / "prep.npz")
        wav = pcm(d / "audio.m4a", True)
        A.append(a_feat(wav))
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
        fr = list(z["frames"])
        V.append(v_feat(fr))
        if z["image224"].size:
            S.append(s_feat(z["image224"]))
        else:
            S.append(np.full(512, np.nan, np.float32))
        g, ng = BF.gaze(d / "Gaze.csv")
        e, ei = BF.eeg(d / "EEG.csv")
        G.append(g)
        E.append(e)
        K.append(key)
        AUD.append(dict(key=key, dur_audio=len(wav) / 16000, n_frames=len(fr), n_face=int(z["n_face"]), gaze_rows=ng,
                        eeg_rows=ei["rows"], eeg_fs=ei["fs"], eeg_quality=ei["quality"], image_sha16=str(z["image_sha16"]),
                        n_words=len(text.split()), has_resized=bool(z["has_resized"])))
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
