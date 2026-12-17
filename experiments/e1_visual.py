"""E1 visual extraction for ONE development participant: official ViT (768-d f32) and CLIP-ViT-B/16 (512-d f16) embeddings (24 small members each) and the official face
crops (one contiguous range, decrypted in memory, never written to disk) -> MediaPipe FaceMesh landmarks (static mode, refined, min_detection_confidence from CONF).
Writes into STAGE_DIR: emb.npz ('VIT|stem', 'clipVIT-B16|stem') and crop_mesh/<stem>.npz (t_ms, lm[T,478,3] f16, hw, jpg_bytes, mesh_found).
Usage (PYTHONPATH=mediapipe deps): e1_visual.py PID STAGE_DIR CONF     Password only from the file named by MDPE_PW_FILE; development participants only (the listings contain no others)."""
import sys, os, io, json, re, struct, subprocess, time, zipfile
import numpy as np
MDPE_TOOLS = os.environ.get('MDPE_TOOLS', 'mdpe_tools')  # folder with fetch_member.py (not distributed)
sys.path.insert(0, MDPE_TOOLS)
from fetch_member import rebuild
import cv2, mediapipe as mp

pid, stage, conf = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
pw = open(os.environ['MDPE_PW_FILE'], 'rb').read().strip()
os.makedirs(stage + '/crop_mesh', exist_ok=True)
L = {p: json.load(open(f'{MDPE_TOOLS}/dev_official_{p}.json', encoding='utf-8')) for p in ('part2', 'part3')}


def rng(url, a, b, tries=8):
    for k in range(tries):
        r = subprocess.run(['curl', '-s', '-L', '-m', '90', '--speed-limit', '30000', '--speed-time', '15', '-r', f'{a}-{b}', url], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == b - a + 1:
            return r.stdout
        time.sleep(min(2 * (k + 1), 10))
    raise RuntimeError('range failed')


def member_bytes(e, data_start_fl_el, data):
    pass


emb = {}
t0 = time.time()
for part in ('part2', 'part3'):
    url = L[part]['url']
    for e in L[part]['entries']:
        if e['pid'] != pid or e['kind'] == 'face':
            continue
        hdr = rng(url, e['offset'], e['offset'] + 29)
        fl, el = struct.unpack('<HH', hdr[26:30])
        e2 = dict(e, lh_flag=struct.unpack('<H', hdr[6:8])[0], lh_time=struct.unpack('<H', hdr[10:12])[0], lh_date=struct.unpack('<H', hdr[12:14])[0])
        s0 = e['offset'] + 30 + fl + el
        data = rng(url, s0, s0 + e['csize'] - 1)
        z = zipfile.ZipFile(io.BytesIO(rebuild(e2, data)))
        arr = np.load(io.BytesIO(z.read(z.infolist()[0], pwd=pw)), allow_pickle=False)
        m = re.search(r'(\d+)[-_](\d+)[-_](\d+)\.npy$', e['name'])
        # the participant comes from the archive folder: the official release has file-name typos (e.g. participant 172 files are named '1722-...')
        emb[f"{e['kind']}|{pid:03d}-{m.group(2)}-{m.group(3)}"] = arr
# official CLIP-B16 files carry a few file-name typos that the Dec-2025 correction did not reach (e.g. 084_22_1 for 084-22-5). Remap only when it is unambiguous:
# the ViT keys are the manifest-consistent reference; an unmatched B16 stem is renamed to the unique ViT stem without B16 that has the same order position.
vit_s = {k.split('|')[1] for k in emb if k.startswith('VIT|')}
b16_s = {k.split('|')[1] for k in emb if k.startswith('clipVIT-B16|')}
missing, extra, fixes = sorted(vit_s - b16_s), sorted(b16_s - vit_s), []
if 0 < len(extra) == len(missing) <= 3:
    for x in extra:
        cand = [m for m in missing if m.split('-')[1] == x.split('-')[1]]
        if len(cand) == 1:
            emb[f'clipVIT-B16|{cand[0]}'] = emb.pop(f'clipVIT-B16|{x}')
            fixes.append(dict(from_stem=x, to_stem=cand[0], rule='same order position, unique'))
            missing.remove(cand[0])
json.dump(fixes, open(stage + '/emb_name_fixes.json', 'w'))
np.savez_compressed(stage + '/emb.npz', **emb)
f = sorted([e for e in L['part2']['entries'] if e['kind'] == 'face' and e['pid'] == pid], key=lambda x: x['offset'])
url = L['part2']['url']
lo = f[0]['offset']
hi = max(x['offset'] + 30 + len(x['name'].encode()) + 64 + x['csize'] for x in f)
block = b''.join(rng(url, p, min(p + (4 << 20), hi) - 1) for p in range(lo, hi, 4 << 20))
fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=conf)
res, fail = {}, 0
for e in f:
    o = e['offset'] - lo
    h = block[o:o + 30]
    assert h[:4] == b'PK\x03\x04'
    fl, el = struct.unpack('<HH', h[26:30])
    e2 = dict(e, lh_flag=struct.unpack('<H', h[6:8])[0], lh_time=struct.unpack('<H', h[10:12])[0], lh_date=struct.unpack('<H', h[12:14])[0])
    try:
        z = zipfile.ZipFile(io.BytesIO(rebuild(e2, block[o + 30 + fl + el:o + 30 + fl + el + e['csize']])))
        jb = z.read(z.infolist()[0], pwd=pw)
        img = cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_COLOR)
        r = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        lm = np.array([[q.x, q.y, q.z] for q in r.multi_face_landmarks[0].landmark], np.float16) if r.multi_face_landmarks else np.full((478, 3), np.nan, np.float16)
        m = re.search(r'(\d+)-(\d+)-(\d+)_(\d+)\.jpg$', e['name'])
        res.setdefault(f'{pid:03d}-{m.group(2)}-{m.group(3)}', []).append((int(m.group(4)), lm, img.shape[:2], len(jb)))
    except Exception:
        fail += 1
for k, v in res.items():
    v.sort(key=lambda x: x[0])
    np.savez_compressed(f'{stage}/crop_mesh/{k}.npz', t_ms=np.array([x[0] for x in v]), lm=np.stack([x[1] for x in v]), hw=np.array([x[2] for x in v]), jpg_bytes=np.array([x[3] for x in v]))
print(json.dumps(dict(pid=pid, n_crops=len(f), clips=len(res), fail=fail, emb_keys=len(emb), conf=conf, sec=round(time.time() - t0, 1))))
