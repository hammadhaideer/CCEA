"""P53-X: EXPLORATORY nested, person-grouped controlled tuning of the CABLE family vs early fusion on SEUMLD.
NOT confirmatory: all 76 participants already contributed to the locked Protocol 52 run (which is untouched).
Design (fixed before any label is read; see CABLE_CONTROLLED_TUNING_PLAN.md):
  outer 5 person-disjoint folds (stratified by any-deceptive person, tag 'p53x:'); inner 4 person-disjoint folds (tag 'p53x-in:').
  Each family selects ONE configuration per outer fold by inner-CV within-person AUROC only; the selected config is refitted on
  the outer training persons and scored once on the outer test persons. Equal budgets: EF 64 configs, CABLE 64 configs.
  The full grid is also scored on the outer folds for a DESCRIPTIVE sensitivity analysis (never used for selection).
Outputs aggregates only. Usage: python tune53x.py --synthetic | --real"""
import hashlib, itertools, json, os, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

SEED, BOOT = 20261206, 2000
PREPS = [(n, f) for n in ('robust', 'zclip') for f in ('all', 'clean')]
LAMS = (10., 1., .1, .01)
EF_GRID = [dict(prep=p, lam=l, r=r) for p in PREPS for l in LAMS for r in (.25, 1., 4., 16.)]                     # 4*4*4 = 64
CB_GRID = [dict(prep=p, lam=l, B=B, alpha=a) for p in PREPS for l in (1., .1) for B in (.5, 1., 2., None) for a in ('fixed', 'learned')]  # 4*2*4*2 = 64
UNI_GRID = [dict(prep=p, lam=l) for p in PREPS for l in LAMS]                                                     # 16 (audio / visual diagnostics)


def fit(X, y, lam, off=None, B=None, learn_alpha=False, pen=None):
    n, d = X.shape; off = np.zeros(n) if off is None else off; pen = np.ones(d) if pen is None else pen
    def f(p):
        w, b = p[:d], p[d]; al = p[d + 1] if learn_alpha else 1.
        u = X @ w + b; t = np.tanh(u / B) if B else None; r = B * t if B else u; s = al * off + r; g = expit(s) - y; dr = (1 - t ** 2) if B else 1.
        L = (np.logaddexp(0, s) - y * s).mean() + lam / 2 * (pen * w) @ w
        G = np.r_[X.T @ (g * dr) / n + lam * pen * w, (g * dr).mean()]
        return L, (np.r_[G, (g * off).mean()] if learn_alpha else G)
    p0 = np.zeros(d + 1 + learn_alpha);
    if learn_alpha: p0[-1] = 1.
    o = minimize(f, p0, jac=True, method='L-BFGS-B', options=dict(maxiter=5000))
    if not np.isfinite(o.fun) or not np.isfinite(o.x).all() or (not o.success and not np.abs(f(o.x)[1]).max() < 1e-4): raise SystemExit('FIT_FAILED')
    w, b = o.x[:d], o.x[d]; al = o.x[d + 1] if learn_alpha else 1.
    def pred(Z, offZ=None, parts=False):
        u = Z @ w + b; r = B * np.tanh(u / B) if B else u; a = 0. if offZ is None else al * offZ
        return (a + r, u, al) if parts else a + r
    return pred


def prep(X, tr, norm, feats):
    X = np.where(np.isfinite(X), X, np.nan); miss = np.isnan(X)
    keep = ~(miss[tr].mean(0) > .5) if feats == 'clean' else np.ones(X.shape[1], bool)
    X, miss = X[:, keep], miss[:, keep]
    if norm == 'robust':
        m = np.nanmedian(np.where(tr[:, None], X, np.nan), 0) if tr.any() else np.zeros(X.shape[1])
        m = np.where(np.isfinite(m), m, 0); Z = np.where(miss, m, X)
        q = np.subtract(*np.nanpercentile(Z[tr], [75, 25], axis=0)); q = np.where(q > 1e-9, q, 1); Z = (Z - m) / q
    else:
        with np.errstate(all='ignore'):
            m = np.nanmean(np.where(tr[:, None], X, np.nan), 0); m = np.where(np.isfinite(m), m, 0); Z = np.where(miss, m, X)
            s = Z[tr].std(0); s = np.where(s > 1e-9, s, 1); Z = np.clip((Z - m) / s, -5, 5)
    ind = miss[:, miss[tr].any(0)].astype(float)
    return np.c_[Z, ind]


def centre(Z, person, question, tr):
    Z = Z.copy()
    for q in np.unique(question):
        i = question == q; Z[i] -= Z[tr & i].mean(0) if (tr & i).any() else 0
    for p in np.unique(person): Z[person == p] -= Z[person == p].mean(0)
    return Z


class Data:
    def __init__(s, A, V, vok, y, person, question):
        s.A, s.V, s.vok, s.y, s.person, s.question, s.n = A, V, vok, y, person, question, len(y); s.cache = {}

    def block(s, key, tr_ix, pr):
        """Design for one block, transformation estimated on training rows only; visual on valid-video rows only (zeros elsewhere)."""
        ck = (key, tr_ix.tobytes(), pr)
        if ck not in s.cache:
            tr = np.zeros(s.n, bool); tr[tr_ix] = True
            use = s.vok if key == 'V' else np.ones(s.n, bool); X = s.V if key == 'V' else s.A
            z = centre(prep(X[use], tr[use], *pr), s.person[use], s.question[use], tr[use])
            full = np.zeros((s.n, z.shape[1])); full[use] = z; s.cache[ck] = full
            if len(s.cache) > 400: s.cache.pop(next(iter(s.cache)))
        return s.cache[ck]


def folds(person, stratum, k, tag):
    f = {}
    for st in (1, 0):
        for j, p in enumerate(sorted({p for p, t in zip(person, stratum) if t == st}, key=lambda p: hashlib.sha256(f'{tag}{p}'.encode()).hexdigest())): f[p] = j % k
    return np.array([f[p] for p in person])


def w_person(s, y, person, each=False):
    out = {}
    for p in np.unique(person):
        i = person == p; a, b = s[i & (y == 1)], s[i & (y == 0)]
        if len(a) and len(b): d = a[:, None] - b[None]; out[p] = ((d > 0) + .5 * (d == 0)).mean()
    return out if each else float(np.mean(list(out.values())))


def score(D, fam, cfg, a, b, anchor=None, parts=False):
    """Fit family `fam` with config on rows a, score rows b. anchor: dict with 'tr' (cross-fitted offsets on a, aligned to a) and 'te' (offsets on b)."""
    y = D.y
    if fam in ('A', 'V'):
        X = D.block(fam, a, cfg['prep'])
        if fam == 'V':
            v = a[D.vok[a]]; return fit(X[v], y[v], cfg['lam'])(X[b])
        return fit(X[a], y[a], cfg['lam'])(X[b])
    if fam == 'EF':
        XA, XV = D.block('A', a, cfg['prep']), D.block('V', a, cfg['prep']); X = np.c_[XA, XV]
        pen = np.r_[np.ones(XA.shape[1]), np.full(XV.shape[1], cfg['r'])]
        return fit(X[a], y[a], cfg['lam'], pen=pen)(X[b])
    if fam == 'CB':
        XV = D.block('V', a, cfg['prep']); offa = anchor['tr']; offb = anchor['te'].copy()
        va = D.vok[a]; model = fit(XV[a][va], y[a][va], cfg['lam'], off=offa[va], B=cfg['B'], learn_alpha=cfg['alpha'] == 'learned')
        al = model(XV[b][:0], offb[:0], parts=True)[2]; out = al * offb; u = np.full(len(b), np.nan); vb = D.vok[b]     # fallback: anchor only, at the fitted anchor scale
        if vb.any():
            sc, uu, _ = model(XV[b][vb], offb[vb], parts=True); out[vb] = sc; u[vb] = uu
        return (out, u) if parts else out
    raise ValueError(fam)


def anchor_for(D, acfg, a, b, stratum, tag):
    """Cross-fitted audio offsets on a (4 person-disjoint folds inside a) and offsets on b from the audio model fitted on all of a."""
    inn = folds(D.person[a], stratum[a], 4, tag); tr = np.empty(len(a))
    for k in range(4): tr[inn == k] = score(D, 'A', acfg, a[inn != k], a[inn == k])
    return dict(tr=tr, te=score(D, 'A', acfg, a, b))


def inner_select(D, fam, grid, idx, stratum, acfg=None):
    inner = folds(D.person[idx], stratum[idx], 4, 'p53x-in:'); res = []
    anchors = {}
    if fam == 'CB':
        for k in range(4): anchors[k] = anchor_for(D, acfg, idx[inner != k], idx[inner == k], stratum, 'p53x-anc:')
    for cfg in grid:
        s = np.empty(len(idx))
        for k in range(4):
            a, b = idx[inner != k], idx[inner == k]
            s[inner == k] = score(D, fam, cfg, a, b, anchors.get(k))
        res.append(w_person(s, D.y[idx], D.person[idx]))
    j = int(np.argmax(res)); return grid[j], res


def boot(S, y, person, thief, pairs, seed=SEED):
    rng = np.random.default_rng(seed); P = np.unique(person); Pt = np.array([p in thief for p in P])
    per = {m: w_person(s, y, person, each=True) for m, s in S.items()}; out = {}
    draws = {m: [] for m in S}
    for _ in range(BOOT):
        pick = np.r_[rng.choice(P[Pt], Pt.sum()), rng.choice(P[~Pt], (~Pt).sum())] if (~Pt).any() else rng.choice(P[Pt], Pt.sum())
        for m in S: draws[m].append(np.mean([per[m][p] for p in pick if p in per[m]]))
    D_ = {m: np.array(v) for m, v in draws.items()}
    for m in S: out[m] = dict(W=float(np.mean(list(per[m].values()))), ci=[float(x) for x in np.percentile(D_[m], [2.5, 97.5])])
    out['pairs'] = {f'{x} - {z}': dict(est=out[x]['W'] - out[z]['W'], ci=[float(v) for v in np.percentile(D_[x] - D_[z], [2.5, 97.5])]) for x, z in pairs}
    return out, per


def run(D):
    y, person = D.y, D.person; positive = set(person[y == 1]); stratum = np.array([p in positive for p in person], int)
    outer = folds(person, stratum, 5, 'p53x:')
    S = {m: np.full(D.n, np.nan) for m in ('A*', 'V*', 'EF*', 'CB*', 'EF_p52cfg', 'CB_p52cfg')}
    grid_scores = {('EF', i): np.full(D.n, np.nan) for i in range(len(EF_GRID))}; grid_scores.update({('CB', i): np.full(D.n, np.nan) for i in range(len(CB_GRID))})
    U = np.full(D.n, np.nan); chosen = []; alphas = []
    p52_ef = EF_GRID.index(dict(prep=('robust', 'all'), lam=1., r=1.))           # nearest fixed analogue (lambda fixed at 1; P52 chose lambda by inner CV)
    p52_cb = CB_GRID.index(dict(prep=('robust', 'all'), lam=1., B=1., alpha='fixed'))
    for k in range(5):
        idx, te = np.flatnonzero(outer != k), np.flatnonzero(outer == k)
        ca, _ = inner_select(D, 'A', UNI_GRID, idx, stratum); cv, _ = inner_select(D, 'V', UNI_GRID, idx, stratum)
        ce, _ = inner_select(D, 'EF', EF_GRID, idx, stratum); cc, _ = inner_select(D, 'CB', CB_GRID, idx, stratum, ca)
        chosen.append(dict(fold=k, A=ca, V=cv, EF=ce, CB=cc))
        S['A*'][te] = score(D, 'A', ca, idx, te); S['V*'][te] = score(D, 'V', cv, idx, te); S['EF*'][te] = score(D, 'EF', ce, idx, te)
        anc = anchor_for(D, ca, idx, te, stratum, 'p53x-anc:')
        S['CB*'][te], U[te] = score(D, 'CB', cc, idx, te, anc, parts=True)
        if cc['alpha'] == 'learned':
            va = D.vok[idx]; XV = D.block('V', idx, cc['prep']); m = fit(XV[idx][va], y[idx][va], cc['lam'], off=anc['tr'][va], B=cc['B'], learn_alpha=True); alphas.append(float(m(XV[te][:1], anc['te'][:1], parts=True)[2]))
        for i, g in enumerate(EF_GRID): grid_scores[('EF', i)][te] = score(D, 'EF', g, idx, te)
        for i, g in enumerate(CB_GRID): grid_scores[('CB', i)][te] = score(D, 'CB', g, idx, te, anc)
        S['EF_p52cfg'][te] = grid_scores[('EF', p52_ef)][te]; S['CB_p52cfg'][te] = grid_scores[('CB', p52_cb)][te]
        print('fold', k, 'done', file=sys.stderr, flush=True)
    if any(not np.isfinite(v).all() for v in S.values()): raise SystemExit('OOF_SCORE')
    thief = set(person[stratum == 1])
    res, per = boot(S, y, person, thief, [('CB*', 'EF*'), ('EF*', 'A*'), ('EF*', 'V*'), ('CB*', 'V*'), ('CB*', 'A*'), ('CB_p52cfg', 'EF_p52cfg')])
    # descriptive sensitivity over the full grids (outer scores; NOT used for selection)
    sens = {}
    for fam, grid in (('EF', EF_GRID), ('CB', CB_GRID)):
        W = np.array([w_person(grid_scores[(fam, i)], y, person) for i in range(len(grid))]); sens[fam] = dict(min=float(W.min()), median=float(np.median(W)), max=float(W.max()))
        for key in grid[0]:
            levels = sorted({str(g[key]) for g in grid}); sens[fam][key] = {lv: float(np.mean([W[i] for i, g in enumerate(grid) if str(g[key]) == lv])) for lv in levels}
        if fam == 'CB':
            for B in ('0.5', '1.0', '2.0', 'None'):
                for a_ in ('fixed', 'learned'): sens[fam][f'B={B},alpha={a_}'] = float(np.mean([W[i] for i, g in enumerate(grid) if str(g['B']) == B and g['alpha'] == a_]))
    # mechanism diagnostics on the tuned CABLE (aggregates only)
    cc_B = [c['CB']['B'] for c in chosen]; diag = {}
    v = np.isfinite(U)
    sat = [float(np.mean(np.abs(U[(outer == k) & v]) / chosen[k]['CB']['B'] > 2)) if chosen[k]['CB']['B'] else 0. for k in range(5)]
    diag['saturation_share_|u|>2B_per_fold'] = sat
    pc = lambda s: np.concatenate([s[person == p] - s[person == p].mean() for p in np.unique(person)])
    order = np.concatenate([np.flatnonzero(person == p) for p in np.unique(person)])
    for m in ('CB*', 'EF*', 'A*', 'V*'):
        z = pc(S[m]); yy = y[order]; diag[f'{m}_within_person_mean_score_deceptive_minus_truthful'] = float(z[yy == 1].mean() - z[yy == 0].mean())
    dlt = np.array([per['CB*'][p] - per['EF*'][p] for p in per['CB*'] if p in per['EF*']])
    diag['per_person_CBstar_minus_EFstar'] = dict(n=int(len(dlt)), q10_q50_q90=[float(x) for x in np.percentile(dlt, [10, 50, 90])], share_positive=float(np.mean(dlt > 0)))
    vs = D.vs if hasattr(D, 'vs') else None
    if vs is not None:
        full = vs >= .999
        for m in ('EF*', 'CB*'):
            diag[f'{m}_W_rows_full_face_coverage'] = w_person(S[m][full], y[full], person[full]); diag[f'{m}_W_rows_partial_or_none'] = w_person(S[m][~full], y[~full], person[~full]) if (~full).sum() > 50 else None
        diag['rows_partial_or_none'] = int((~full).sum())
    diag['learned_alpha_per_fold_when_selected'] = alphas
    corrAV = float(np.corrcoef(S['A*'], S['V*'])[0, 1]); diag['corr_tuned_audio_visual_scores'] = corrAV
    return dict(status='EXPLORATORY_NOT_CONFIRMATORY', results=res, chosen=[{k_: (str(v_) if k_ != 'fold' else v_) for k_, v_ in c.items()} for c in chosen],
                sensitivity=sens, diagnostics=diag, budgets=dict(EF=len(EF_GRID), CB=len(CB_GRID), A=len(UNI_GRID), V=len(UNI_GRID)),
                counts=dict(answers=int(D.n), persons=int(len(np.unique(person))), deceptive=int(y.sum())))


def synthetic():
    g = np.random.default_rng(3); P, Q = 40, 20; person = np.repeat(np.arange(P), Q).astype(str); question = np.tile(np.arange(Q), P).astype(str)
    thief = np.repeat(np.arange(P), Q) < 30; y = ((g.random(P * Q) < .35) & thief).astype(float)
    A = g.normal(size=(P * Q, 12)); A[:, 0] += .4 * y; V = g.normal(size=(P * Q, 10)); V[:, 0] += .5 * y; V[g.random(V.shape) < .05] = np.nan; V[:, 9] = np.nan
    D = Data(A, V, g.random(P * Q) < .95, y, person, question); D.vs = np.where(g.random(P * Q) < .8, 1., .5); return run(D)


def real():
    import csv, io, re, zipfile
    here = Path(__file__).resolve().parent; c52 = here.parent / 'CABLE_FINAL_20261201'; root = Path(r'C:\SEUMLD\original_archive'); priv = root / 'private_c2'
    out = here / 'tune53x_results.json'
    if out.exists(): raise SystemExit('RESULT_EXISTS')
    sys.path.insert(0, os.path.join(os.environ.get('SEUMLD_TOOLS', 'seumld_tools'), 'custodian')); import stage_b1 as b1, stage_b4 as b4
    sys.path.insert(0, str(c52)); from run_protocol52 import checked_join
    sys.path.insert(0, str(c52 / 'c2_generic_20261202')); import private_bundle as pb
    me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if not any(f'tune53x={me}' in l for l in (here.parents[1] / 'DECISIONS.md').read_text(encoding='utf8').splitlines() if l.startswith('- P53X FROZEN ')): raise SystemExit('NOT_FROZEN')
    cfg = json.loads((priv / 'config.json').read_text()); cross = json.loads((priv / 'crosswalk.json').read_text())['bindings']; npz = np.load(priv / 'features.npz')
    arch = json.loads((root / 'stage_a_report.json').read_text())['archive_sha256']; pb._verify(priv, (priv / 'key.bin').read_bytes(), arch, hashlib.sha256((priv / 'config.json').read_bytes()).hexdigest())
    c = b1.load_tool(json.loads((root / 'custody_log.json').read_text())['tool_sha256']); z = zipfile.ZipFile(root / 'SEUMLD.zip')
    members = [i for i in z.infolist() if c.decoded(i) == cfg['index_path']]
    if len(members) != 1: raise SystemExit('INDEX_MEMBER')
    rows = list(csv.reader(io.StringIO(z.read(members[0]).decode('utf-8-sig')))); head, body = rows[0], rows[1:]
    key_of = lambda b: f"{b['person']:0>3}_{b['question']}"; keys = {key_of(b) for b in cross}
    idc = [j for j in range(len(head)) if {r[j] for r in body} == keys]
    lab = [j for j in range(len(head)) if j not in idc and not re.search(b4.PROTECTED['FOLD'], b4.norm(head[j])) and sorted(np.unique([r[j] for r in body], return_counts=True)[1].tolist()) == [1112, 2112]]
    if len(idc) != 1 or len(lab) != 1: raise SystemExit('TABLE_LAYOUT')
    u, n = np.unique([r[lab[0]] for r in body], return_counts=True)
    y, P, Q = checked_join(npz['ids'], cross, ((k + 1, r[idc[0]], r[lab[0]]) for k, r in enumerate(body)), key_of, str(u[np.argmax(n)]), str(u[np.argmin(n)]))
    ok = npz['audio_valid'].astype(bool); q = npz['quality']
    D = Data(np.c_[npz['audio'], q][ok], np.c_[npz['video_mean'], npz['video_sd'], npz['head_motion_proxy']][ok], npz['video_valid'].astype(bool)[ok], y[ok], np.asarray(P)[ok], np.asarray(Q)[ok])
    D.vs = np.where(npz['video_valid'][ok], npz['video_valid_share'][ok][:, :21].mean(1), 0.)
    res = run(D); res['runner_sha256'] = me
    with open(out, 'x', encoding='utf8') as fh: json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    if sys.argv[1:] == ['--synthetic']: BOOT = 100; print(json.dumps(synthetic(), indent=1))
    elif sys.argv[1:] == ['--real']: real()
