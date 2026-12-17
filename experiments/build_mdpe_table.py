"""Build the clip-level feature table for the MDPE development experiment from the per-participant extraction outputs (label-free; labels are joined later).
Per clip (stem 'PPP-order-qid') the arms are:
  A62        62-d acoustic summary (DOLOS-frozen extractor)
  WLM_ALL    WavLM-Base+ equal-weight 12-layer mean: time-mean (768) + time-SD (768)
  WLM_DEEP   mean over layers 9-12 of the per-layer time means (768)   [pre-specified exploratory arm motivated by the DOLOS layer diagnostic]
  VG_VIT     official ViT embeddings (768-d/crop at 2 fps): mean + SD over crops (1536)
  VG_B16     official CLIP-ViT-B/16 (512-d): mean + SD (1024)
  VL_LOCAL   crop-derived local facial features: 9 face-only measures (gaze h/v, eye opening, brow, mouth opening, lip width, yaw/pitch/roll proxies) x (mean, SD)
             + 6 part-level motion-energy terms (brow, eye, mouth, nose, jaw, cheek regions; per-region mean landmark displacement between consecutive 2 fps crops,
             global translation removed, normalised by inter-ocular distance)  -> 24 dims
Usage (miniconda python): build_mdpe_table.py PILOT_ROOT OUT_NPZ PID[,PID...]"""
import sys, os, glob
import numpy as np

root, out = sys.argv[1], sys.argv[2]
E1 = '--e1' in sys.argv           # E1 layout: features/PPP/{audio62,wavlm,emb.npz,crop_mesh/<stem>.npz}
FE = f'{root}/features' if E1 else f'{root}/features'
OV = f'{root}/official_visual'
if sys.argv[3] == 'all':
    import csv as _csv
    pids = sorted(int(r['participant']) for r in _csv.DictReader(open(sys.argv[4])) if r['partition'] == 'development')   # 4th arg: split csv (reserve rows are never used)
else:
    pids = [int(x) for x in sys.argv[3].split(',')]
NAMES = ['gaze_h', 'gaze_v', 'eye_open', 'brow', 'mouth_open', 'lip_width', 'yaw', 'pitch', 'roll']
REG = dict(brow=[70, 63, 105, 66, 107, 336, 296, 334, 293, 300], eye=[33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380],
           mouth=[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409], nose=[1, 2, 98, 327, 168],
           jaw=[152, 148, 176, 149, 150, 377, 400, 378, 379, 365], cheek=[234, 454, 50, 280, 205, 425])
ANCH = [1, 168, 234, 454]


def measures(F, px):
    f = lambda i: F[:, i, :2].astype(float) * np.asarray(px, float)
    eR, eL = (f(33) + f(133)) / 2, (f(263) + f(362)) / 2
    iod = np.linalg.norm(eL - eR, axis=1)
    iod[iod < 1e-6] = np.nan
    wR, wL = np.linalg.norm(f(133) - f(33), axis=1), np.linalg.norm(f(263) - f(362), axis=1)
    cheek = np.linalg.norm(f(454) - f(234), axis=1)
    gh = 0.5 * ((f(468)[:, 0] - eR[:, 0]) / wR + (f(473)[:, 0] - eL[:, 0]) / wL)
    gv = 0.5 * ((f(468)[:, 1] - (f(159)[:, 1] + f(145)[:, 1]) / 2) / wR + (f(473)[:, 1] - (f(386)[:, 1] + f(374)[:, 1]) / 2) / wL)
    eo = 0.5 * ((f(145)[:, 1] - f(159)[:, 1]) / wR + (f(374)[:, 1] - f(386)[:, 1]) / wL)
    brow = 0.5 * ((eR[:, 1] - f(105)[:, 1]) + (eL[:, 1] - f(334)[:, 1])) / iod
    mo = (f(14)[:, 1] - f(13)[:, 1]) / iod
    lw = np.linalg.norm(f(291) - f(61), axis=1) / iod
    yaw = (f(1)[:, 0] - (f(234)[:, 0] + f(454)[:, 0]) / 2) / cheek
    emid = (eR + eL) / 2
    pitch = (f(1)[:, 1] - emid[:, 1]) / (f(152)[:, 1] - emid[:, 1] + 1e-6)
    roll = np.arctan2(eL[:, 1] - eR[:, 1], eL[:, 0] - eR[:, 0])
    return dict(gaze_h=gh, gaze_v=gv, eye_open=eo, brow=brow, mouth_open=mo, lip_width=lw, yaw=yaw, pitch=pitch, roll=roll), iod


def local_features(lm, hw):
    px = (float(np.median(hw[:, 1])), float(np.median(hw[:, 0])))
    m, iod = measures(lm, px)
    v = []
    for k in NAMES:
        x = m[k][np.isfinite(m[k])]
        v += [x.mean(), x.std()] if x.size >= 3 else [np.nan, np.nan]
    P = lm[:, :, :2].astype(float) * np.asarray(px)
    ok = np.isfinite(P[:, 1, 0])
    for r, idx in REG.items():
        d = []
        for t in range(1, len(P)):
            if ok[t] and ok[t - 1]:
                shift = (P[t, ANCH] - P[t - 1, ANCH]).mean(0)
                disp = np.linalg.norm((P[t, idx] - P[t - 1, idx]) - shift, axis=1).mean() / np.nanmean([iod[t], iod[t - 1]])
                d.append(disp)
        v.append(np.mean(d) if len(d) >= 2 else np.nan)
    return np.array(v)


cols = dict(pid=[], order=[], qid=[], A62=[], WLM_ALL=[], WLM_DEEP=[], VG_VIT=[], VG_B16=[], VL_LOCAL=[], crop_face_rate=[], n_crops=[], dur=[])
with np.errstate(all='ignore'):
    for pid in pids:
        ef = f'{FE}/{pid:03d}/emb.npz' if E1 else f'{OV}/emb_{pid:03d}.npz'
        if not (os.path.exists(ef) and os.path.exists(f'{FE}/{pid:03d}/COMPLETE.json')):
            print('skip', pid, '(missing official features or COMPLETE marker)')
            continue
        E = np.load(ef)
        for a in sorted(glob.glob(f'{FE}/{pid:03d}/audio62/*.npz')):
            s = os.path.basename(a)[:-4]
            p, o, q = [int(x) for x in s.split('-')]
            w, cz = f'{FE}/{pid:03d}/wavlm/{s}.npz', (f'{FE}/{pid:03d}/crop_mesh/{s}.npz' if E1 else f'{OV}/crop_mesh_{s}.npz')
            if not (os.path.exists(w) and os.path.exists(cz) and f'VIT|{s}' in E.files):
                continue
            A, W, C = np.load(a), np.load(w), np.load(cz)
            vit, b16 = E[f'VIT|{s}'].astype(np.float32), E[f'clipVIT-B16|{s}'].astype(np.float32)
            cols['pid'].append(p); cols['order'].append(o); cols['qid'].append(q)
            cols['A62'].append(A['rec']); cols['WLM_ALL'].append(np.concatenate([W['mean'], W['sd']])); cols['WLM_DEEP'].append(W['layers'][8:12].mean(0))
            cols['VG_VIT'].append(np.concatenate([vit.mean(0), vit.std(0)])); cols['VG_B16'].append(np.concatenate([b16.mean(0), b16.std(0)]))
            cols['VL_LOCAL'].append(local_features(C['lm'], C['hw']))
            cols['crop_face_rate'].append(float(np.isfinite(C['lm'][:, 1, 0].astype(float)).mean())); cols['n_crops'].append(len(C['t_ms'])); cols['dur'].append(float(A['dur']))
arr = {k: np.array(v) for k, v in cols.items()}
np.savez(out, **arr)
print('clips', len(arr['pid']), 'participants', len(set(arr['pid'])), {k: arr[k].shape for k in ('A62', 'WLM_ALL', 'WLM_DEEP', 'VG_VIT', 'VG_B16', 'VL_LOCAL')})
print('VL_LOCAL nan fraction', float(np.isnan(arr['VL_LOCAL']).mean()), 'crop face rate median', float(np.median(arr['crop_face_rate'])))
