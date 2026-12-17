"""E1 feature extraction driver (development participants only, label-free). Per participant, concurrently:
  (A) 24 raw WAV members (range fetch + ZipCrypto decrypt, CRC-checked) -> 62-d acoustic summary + WavLM-Base+ (GPU); WAVs deleted afterwards.
  (B) official ViT / CLIP-B16 embeddings + official face crops -> FaceMesh landmarks (e1_visual.py). Raw VIDEO is not downloaded.
Integrity: atomic single-instance lock, per-participant lock dir, private per-participant buffer, staging directory published by one atomic rename together with
COMPLETE.json (file list + sha256 + checks), flock-serialised ledger, never overwrites a COMPLETE directory, failures quarantined (never deleted).
Usage: e1_extract.py --root DIR [--participants LIST|all] [--limit N]"""
import argparse, atexit, csv, fcntl, hashlib, io, json, os, shutil, struct, subprocess, sys, time, uuid, zipfile
from concurrent.futures import ThreadPoolExecutor
_E = os.environ.get
sys.path.insert(0, _E('MDPE_TOOLS', 'mdpe_tools'))
from fetch_member import rebuild

T = _E('MDPE_TOOLS', 'mdpe_tools')
S = _E('CCEA_WORK', 'work')
PY = _E('CCEA_PYTHON', sys.executable)
PATHX = os.environ.get('PATH', '')
ENV_AUDIO, ENV_WAVLM = S + '/pr_helcav_dolos_20261119/deps', S + '/envs/torchaudio_2_1_2'
ENV_MP = S + '/cable_dolos_technical_20261113/visual_smoke/deps_recovery'
RUN_ID = uuid.uuid4().hex[:8]
CONF = '0.2'
ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True)
ap.add_argument('--participants', default='all')
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--workers', type=int, default=1)
g = ap.parse_args()
FEAT, STAGE, QUAR, BUF = f'{g.root}/features', f'{g.root}/_stage', f'{g.root}/_quarantine', _E('CCEA_BUFFER', 'work/buffer_e1')
LEDGER, LOCK = f'{g.root}/e1_ledger.jsonl', _E('CCEA_LOCK', 'work/e1.lock')
pw = open(os.environ['MDPE_PW_FILE'], 'rb').read().strip()


def log(m):
    print(f'[{time.strftime("%m-%d %H:%M:%S")}][{RUN_ID}] {m}', flush=True)


def alive(pid):
    try:
        return 'e1_extract' in open(f'/proc/{pid}/cmdline', 'rb').read().decode('latin1')
    except OSError:
        return False


def take_lock():
    for _ in range(2):
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.write(fd, json.dumps(dict(pid=os.getpid(), run_id=RUN_ID)).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                old = json.load(open(LOCK))
            except Exception:
                old = {}
            if alive(old.get('pid', -1)):
                return False
            os.rename(LOCK, LOCK + f'.stale.{int(time.time())}')
    return False


if not take_lock():
    print('REFUSING TO START: another E1 driver holds the lock')
    sys.exit(5)
atexit.register(lambda: os.path.exists(LOCK) and json.load(open(LOCK)).get('run_id') == RUN_ID and os.remove(LOCK))
for d in (FEAT, STAGE, QUAR, BUF):
    os.makedirs(d, mode=0o700, exist_ok=True)
for d_ in sorted(os.listdir(g.root)):
    if d_.startswith('_lock_'):
        shutil.rmtree(f'{g.root}/{d_}', ignore_errors=True)
for d_ in sorted(os.listdir(STAGE)):
    shutil.move(f'{STAGE}/{d_}', f'{QUAR}/{d_}_interrupted_{RUN_ID}')
for d_ in sorted(os.listdir(BUF)):
    shutil.rmtree(f'{BUF}/{d_}', ignore_errors=True)
split = {int(r['participant']): r['partition'] for r in csv.DictReader(open(T + '/MDPE_SPLIT_v1.csv'))}
dev = sorted(p for p, v in split.items() if v == 'development')
order = sorted(dev, key=lambda p: hashlib.sha256(f'mdpe-e1-order-v1:{p:03d}'.encode()).hexdigest())   # label-independent order
todo = order if g.participants == 'all' else [int(x) for x in g.participants.split(',')]
assert all(split[p] == 'development' for p in todo), 'non-development participant requested'
acd = json.load(open(_E('MDPE_AUDIO_CD', 'mdpe_tools/audio_cd.json'), encoding='utf-8'))
aname = {e['name'].split('/')[-1][:-4]: e['name'] for e in acd['entries'] if e['name'].endswith('.wav')}
aurl = acd['url']


def rng(url, a, b, tries=8):
    for k in range(tries):
        r = subprocess.run(['curl', '-s', '-L', '-m', '90', '--speed-limit', '30000', '--speed-time', '15', '-r', f'{a}-{b}', url], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == b - a + 1:
            return r.stdout
        time.sleep(min(2 * (k + 1), 10))
    raise RuntimeError('range failed')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def get_wav(stem, wd):
    nm = aname[stem]
    e = next(x for x in acd['entries'] if x['name'] == nm)
    hdr = rng(aurl, e['offset'], e['offset'] + 29)
    fl, el = struct.unpack('<HH', hdr[26:30])
    e2 = dict(e, lh_flag=struct.unpack('<H', hdr[6:8])[0], lh_time=struct.unpack('<H', hdr[10:12])[0], lh_date=struct.unpack('<H', hdr[12:14])[0])
    s0 = e['offset'] + 30 + fl + el
    data = b''.join(rng(aurl, s0 + p, s0 + min(p + (4 << 20), e['csize']) - 1) for p in range(0, e['csize'], 4 << 20))
    z = zipfile.ZipFile(io.BytesIO(rebuild(e2, data)))
    blob = z.read(z.infolist()[0], pwd=pw)
    fd = os.open(f'{wd}/{stem}.wav', os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'wb') as f:
        f.write(blob)
    return len(data), len(blob)


def run(cmd, envx, logf):
    env = dict(os.environ, PATH=PATHX, OMP_NUM_THREADS='1', **envx)
    t = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    open(logf, 'a').write(f'$ {" ".join(cmd[:3])}\nrc={r.returncode}\n' + (r.stdout or '')[-500:] + (r.stderr or '')[-300:].replace(pw.decode('latin1'), '***') + '\n')
    return r.returncode, round(time.time() - t, 1)


def audio_branch(pid, stems, stage, wd):
    with ThreadPoolExecutor(g.threads) as ex:
        sizes = list(ex.map(lambda s: get_wav(s, wd), stems))
    lg = f'{stage}/extract.log'
    r1 = run([PY, f'{T}/ex_audio.py', wd, f'{stage}/audio62'], dict(PYTHONPATH=ENV_AUDIO), lg)
    r2 = run([PY, f'{T}/ex_wavlm.py', wd, f'{stage}/wavlm'], dict(PYTHONPATH=ENV_WAVLM), lg)
    return dict(fetched=sum(s[0] for s in sizes), decrypted=sum(s[1] for s in sizes), audio62=r1, wavlm=r2)


def visual_branch(pid, stage):
    r = run([PY, f'{T}/e1_visual.py', str(pid), stage, CONF], dict(PYTHONPATH=ENV_MP), f'{stage}/extract.log')
    return dict(visual=r)


def process(pid):
    t0 = time.time()
    rec = dict(participant=pid, ok=False)
    stems = sorted(s for s in aname if s.startswith(f'{pid:03d}-'))
    stage, wd = f'{STAGE}/{pid:03d}', f'{BUF}/{pid:03d}'
    shutil.rmtree(stage, ignore_errors=True)
    shutil.rmtree(wd, ignore_errors=True)
    os.makedirs(stage, mode=0o700)
    os.makedirs(wd, mode=0o700)
    try:
        with ThreadPoolExecutor(2) as ex:
            fa, fv = ex.submit(audio_branch, pid, stems, stage, wd), ex.submit(visual_branch, pid, stage)
            rec.update(fa.result())
            rec.update(fv.result())
        import numpy as np
        chk = dict(audio62=0, wavlm=0, crop_mesh=0, emb_keys=0, problems=[])
        chk['audio62'] = len([f for f in os.listdir(f'{stage}/audio62') if f.endswith('.npz')]) if os.path.isdir(f'{stage}/audio62') else 0
        chk['wavlm'] = len([f for f in os.listdir(f'{stage}/wavlm') if f.endswith('.npz')]) if os.path.isdir(f'{stage}/wavlm') else 0
        chk['crop_mesh'] = len(os.listdir(f'{stage}/crop_mesh')) if os.path.isdir(f'{stage}/crop_mesh') else 0
        E = np.load(f'{stage}/emb.npz') if os.path.exists(f'{stage}/emb.npz') else None
        chk['emb_keys'] = len(E.files) if E is not None else 0
        if E is not None:
            for s in stems:
                try:
                    a, b, c = E[f'VIT|{s}'], E[f'clipVIT-B16|{s}'], np.load(f'{stage}/crop_mesh/{s}.npz')
                    # ViT embeddings and crops must align 1:1. The official CLIP-B16 files carry a different number of frames than the crops in many clips (fewer overall: e.g. 710 vs 814 for one participant; not a clip permutation): this is a property of the official release, recorded per clip and NOT fatal because E1 pools B16 over time (mean+SD)
                    if len(a) != len(c['t_ms']) or a.shape[1] != 768 or b.shape[1] != 512 or not np.isfinite(a).all() or not np.isfinite(b.astype(float)).all() or len(b) < 1:
                        chk['problems'].append(f'{s}: embedding/crop mismatch or non-finite')
                    elif len(b) != len(c['t_ms']):
                        chk.setdefault('b16_frame_count_discrepancy', []).append(f'{s}:{len(b) - len(c["t_ms"])}')
                except Exception as ex_:
                    chk['problems'].append(f'{s}: {type(ex_).__name__}')
        for s in stems:
            try:
                A, W = np.load(f'{stage}/audio62/{s}.npz'), np.load(f'{stage}/wavlm/{s}.npz')
                rr = np.delete(A['rec'], np.arange(7, 13)) if A['rec'].shape == (62,) else None   # F0 statistics (dims 7-12) are legitimately undefined for clips without voiced frames; every other dimension must be finite
                if rr is None or not np.isfinite(rr).all() or W['layers'].shape != (12, 768) or not np.isfinite(W['layers']).all():
                    chk['problems'].append(f'{s}: audio bad')
            except Exception as ex_:
                chk['problems'].append(f'{s}: audio {type(ex_).__name__}')
        rec['checks'] = dict(chk, problems=chk['problems'][:5], n_problems=len(chk['problems']))
        notes = chk.get('b16_frame_count_discrepancy', [])
        ok = chk['audio62'] == len(stems) == chk['wavlm'] == chk['crop_mesh'] and chk['emb_keys'] == 2 * len(stems) and not chk['problems'] and len(stems) == 24 and rec['audio62'][0] == 0 and rec['wavlm'][0] == 0 and rec['visual'][0] == 0
        if ok:
            files = {}
            for d, _, fs in os.walk(stage):
                for f in fs:
                    p = os.path.join(d, f)
                    files[os.path.relpath(p, stage)] = dict(sha256=sha(p), bytes=os.path.getsize(p))
            json.dump(dict(participant=pid, run_id=RUN_ID, n_clips=len(stems), conf=CONF, b16_frame_count_discrepancy=notes, files=files, created=time.strftime('%Y-%m-%dT%H:%M:%S')), open(f'{stage}/COMPLETE.json', 'w'))
            if os.path.exists(f'{FEAT}/{pid:03d}'):
                raise RuntimeError('final directory exists')
            os.rename(stage, f'{FEAT}/{pid:03d}')
        rec['ok'] = ok
    except Exception as ex:
        rec['error'] = type(ex).__name__ + ': ' + str(ex)[:80].replace(pw.decode('latin1'), '***')
    finally:
        shutil.rmtree(wd, ignore_errors=True)
        if not rec['ok'] and os.path.exists(stage):
            shutil.move(stage, f'{QUAR}/{pid:03d}_failed_{RUN_ID}')
    rec.update(total_sec=round(time.time() - t0, 1), free_gb=round(shutil.disk_usage(g.root).free / 1e9, 2))
    return rec


def one(pid):
    if os.path.exists(f'{FEAT}/{pid:03d}/COMPLETE.json'):
        return 0
    if shutil.disk_usage(g.root).free / 1e9 < 1.5:
        log('GUARD STOP: <1.5 GB free on the data disk')
        return -1
    pl = f'{g.root}/_lock_{pid:03d}'
    try:
        os.mkdir(pl)
    except FileExistsError:
        log(f'{pid}: locked, skipping')
        return 0
    try:
        rec = process(pid)
        rec.update(run_id=RUN_ID, driver_pid=os.getpid(), ts=time.strftime('%Y-%m-%dT%H:%M:%S'))
        with open(LEDGER, 'a') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps(rec) + chr(10))
            fcntl.flock(f, fcntl.LOCK_UN)
        log(json.dumps(rec)[:260])
    finally:
        shutil.rmtree(pl, ignore_errors=True)
    return 1


if g.limit:
    todo = todo[:g.limit + len([p for p in todo if os.path.exists(f'{FEAT}/{p:03d}/COMPLETE.json')])]
with ThreadPoolExecutor(g.workers) as ex:
    res = list(ex.map(one, todo))
log(f'driver finished ({sum(r for r in res if r > 0)} participants processed this run)')
