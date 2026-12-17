"""Protocol 71 (PROTOCOL_P71_ANSWER_PROGRESSION.md): late-minus-early token-state contrast of each transcript.

Usage: p71_progression.py encode TABLE SPLIT TEXT_DIR MODEL OUT
       p71_progression.py run    TABLE SPLIT TEXT_DIR LABELS OUT REF_DRAWS_NPZ
Frozen P54 code is imported unchanged; only e10.design is wrapped to append the 32 contrast components to T_b."""
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LAYER, NPC, MAXTOK = 20, 32, 1024


def contrast(h):
    """h: tokens x dims."""
    k = len(h) // 2
    return h[-k:].mean(0) - h[:k].mean(0) if k else np.zeros(h.shape[1])


def encode(table, split, text_dir, model_dir, out):
    import torch
    from transformers import AutoModel, AutoTokenizer
    import e10_text_acoustic as e10
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir, torch_dtype=torch.float16)
    model.layers = model.layers[:LAYER]
    model.norm = torch.nn.Identity()
    model.cuda().eval()
    keys = e10.e1_inputs(Path(table), Path(split))
    rows = [k for k in keys if k[2] >= 4]
    X, empty = [], 0
    with ExitStack() as stack:
        archives = e10.find_archives(Path(text_dir), stack)
        indices, _ = e10.member_indices(archives, keys)
        archive = archives["transcript"][1]
        for i, key in enumerate(rows):
            text = e10.member_text(archive[indices["transcript"][key]])
            text = "".join(line.strip() for line in text.splitlines())
            ids = tok(text, add_special_tokens=False, truncation=True, max_length=MAXTOK)["input_ids"]
            if len(ids) < 2:
                empty += 1
                X.append(np.zeros(model.config.hidden_size))
                continue
            with torch.no_grad():
                h = model(torch.tensor([ids], device="cuda"), use_cache=False).last_hidden_state[0]
            X.append(contrast(h.double().cpu().numpy()))
            if i % 500 == 0:
                print("encoded", i, flush=True)
    X = np.stack(X)
    assert np.isfinite(X).all()
    np.savez(out / "contrast.npz", X=X, pid=[k[0] for k in rows], qid=[k[2] for k in rows])
    print("ENCODE_DONE", X.shape, "short", empty, flush=True)


def wrap_design(e10):
    orig = e10.design

    def design(table, blocks, train, test, donor=None):
        assert donor is None
        if "T_b" in blocks:
            X = table.features["K_raw"]
            mean = X[train].mean(0)
            vt = np.linalg.svd(X[train] - mean, full_matrices=False)[2][:NPC]
            table.features["K"] = (X - mean) @ vt.T
            blocks = (*blocks, "K")
        return orig(table, blocks, train, test)

    e10.design = design


def run(table, split, text_dir, labels, out, ref):
    import cerm_p1 as R
    import cqi_p1 as cq
    import e10_text_acoustic as e10
    import e11_at_b1 as e11
    import p54_ccea as P
    out = Path(out)
    assert not (out / "results_P71.json").exists(), "already run"
    t = R.load(SimpleNamespace(table=Path(table), split=Path(split), text_dir=Path(text_dir), labels=Path(labels)))
    z = np.load(out / "contrast.npz")
    where = {(int(p), int(q)): i for i, (p, q) in enumerate(zip(z["pid"], z["qid"]))}
    t.features["K_raw"] = z["X"][[where[(int(p), int(q))] for p, q in zip(t.pid, t.qid)]]
    wrap_design(e10)
    n = len(t.y)
    S = {"C2+K": np.full(n, np.nan), "CCEA+K": np.full(n, np.nan)}
    INFO = {}
    for f, inner, (tr, te) in e10.fold_splits(t):
        t0 = time.time()
        z2, oof2, c2 = e10.fit_arm_fold(t, P.ALLB, inner, (tr, te))
        sp = {m: e10.fit_arm_fold(t, P.SPEC[m], inner, (tr, te)) for m in P.MODS}
        sel, info = P.select_fold(t, e10, inner, tr, te, {"C2": c2, **{m: sp[m][2] for m in P.MODS}})
        Rs = P.Resid(t, e10, tr, te, (oof2, z2), {m: (sp[m][1], sp[m][0]) for m in P.MODS})
        C, kw = sel["CCEA"]
        xa, xb = Rs.X(C, **kw)
        score = P.fit_offset(xa, t.y[tr], Rs.oa, xb, Rs.ob, C, "CCEA+K refit")
        assert score is not None, "outer refit failed to converge"
        S["C2+K"][te], S["CCEA+K"][te] = z2, score
        info.update(C_outer=c2, seconds=time.time() - t0)
        INFO[str(f)] = info
        print("fold", f, "seconds", round(info["seconds"]), flush=True)
    pairs = e11.Pairs(t.pid, t.y, t.duration)
    M = cq.multiplicities(t, np.arange(n), P.BOOT, P.BSEED)
    D = {k: cq.w_draws(*cq.person_credit(pairs, s), M) for k, s in S.items()}
    r = np.load(ref)
    assert abs(r["C2"][0] - .620793) < 5e-7 and abs(r["CCEA"][0] - .619130) < 5e-7, "reference draws are not P54"
    D.update(C2=r["C2"], CCEA=r["CCEA"])

    def diff(a, b):
        v = D[a] - D[b]
        return dict(point=float(v[0]), ci95=[float(np.quantile(v[1:], q)) for q in (.025, .975)])

    pairsd = {f"{a} - {b}": diff(a, b) for a, b in (("CCEA+K", "C2"), ("CCEA+K", "C2+K"), ("C2+K", "C2"), ("CCEA+K", "CCEA"))}
    g, att = pairsd["CCEA+K - C2"], pairsd["CCEA+K - C2+K"]
    gate = bool(g["point"] >= .010 and g["ci95"][0] > 0)
    res = dict(protocol="71_ANSWER_PROGRESSION", gate_pass=gate, attribution_pass=bool(gate and att["ci95"][0] > 0),
               W={k: float(v[0]) for k, v in D.items()}, pairs=pairsd, fold_info=INFO, convergence_failures=P.FAILS)
    np.savez(out / "draws_P71.npz", **D)
    json.dump(res, open(out / "results_P71.json", "w"), indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("gate_pass", "attribution_pass", "W", "pairs")}, indent=1))


if __name__ == "__main__":
    h = np.arange(10.).reshape(5, 2)
    assert np.allclose(contrast(h), h[3:].mean(0) - h[:2].mean(0)) and not contrast(h[:1]).any()
    {"encode": encode, "run": run}[sys.argv[1]](*sys.argv[2:])
