"""E10, MDPE development only, with aggregate output.

Run: TABLE.npz SPLIT.csv TEXT_DIR LABELS_DIR OUTPUT.json --git-commit HASH
Inspect: TABLE.npz SPLIT.csv TEXT_DIR --inspect (three clips, no labels)
Check: --self-test (entirely synthetic)
"""

import argparse
import os
from joblib import Parallel, delayed
import ast
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import platform
import re
import warnings
from zipfile import BadZipFile

import numpy as np
from scipy.special import expit
from scipy.spatial.distance import cdist
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

import e9_audio_increment as e9


CS = (1e-4, 3e-4, 1e-3, 1e-2, 1e-1, 1.0)
SEED = 20261201
SYNTHETIC_SEED = 20261202
BOOT_DRAWS = 2000
PERMUTATIONS = 100
SOLVER = os.environ.get('E10_SOLVER', 'sklearn')  # execution backend only
TORCH_TOL = float(os.environ.get('E10_TORCH_TOL', '1e-8'))  # solver convergence only; v1 GPU run used 1e-6 and failed the equivalence validator
N_JOBS = int(os.environ.get('E10_N_JOBS', '1'))  # execution only; results do not depend on it
PEOPLE, MAIN_ROWS, WARMUPS = 153, 3213, 459
QUESTIONS = np.arange(4, 25)
FAMILIES = {"sbertchinesegeneralv2": "T_s", "baichuan13bbase": "T_b",
            "transcriptions": "transcript"}
TEXT_ARMS = ("T_s", "T_b")
MEMBER = re.compile(r"[^/]+/([0-9]+)/([0-9]+)-([0-9]+)-([0-9]+)\.(?:csv|txt)", re.I)
METRICS = (*e9.METRICS, "brier", "calibration_slope")
W = METRICS[0]


@dataclass(frozen=True)
class Table:
    pid: np.ndarray
    order: np.ndarray
    qid: np.ndarray
    y: np.ndarray
    fold: np.ndarray
    duration: np.ndarray
    chars: np.ndarray
    features: dict


def e1_inputs(table, split, labels=None):
    """Reuse E1's input/label block, without executing its models or output code."""
    tree = ast.parse(e9.E1.read_bytes(), filename=str(e9.E1))
    positions = {node.targets[0].id: i for i, node in enumerate(tree.body)
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    last = "sp" if labels is None else "fold"
    block = ast.Module(body=tree.body[positions["T"]:positions[last] + 1], type_ignores=[])
    with ExitStack() as stack:
        def managed_open(*args, **kwargs):
            return stack.enter_context(open(*args, **kwargs))

        context = dict(np=np, csv=csv, open=managed_open, split=split, labdir=labels,
                       table=managed_open(table, "rb"))
        try:
            exec(compile(block, str(e9.E1), "exec", optimize=0), context)
            arrays = context["T"]
            metadata = [arrays[k] for k in ("pid", "order", "qid")]
            if not all(a.ndim == 1 and a.shape == metadata[0].shape and np.isfinite(a).all()
                       and (a == a.astype(int)).all() for a in metadata):
                raise ValueError
            keys = [tuple(map(int, row)) for row in zip(*metadata)]
            people = set(metadata[0].astype(int))
            if len(people) != PEOPLE or people != context["sp"].keys():
                raise ValueError
            if {row[1] for row in context["sp"].values()} != set(range(5)):
                raise ValueError
            if len(set(keys)) != len(keys) or not np.isin(metadata[2], np.arange(1, 25)).all():
                raise ValueError
            selected = metadata[2] >= 4
            if int(selected.sum()) != MAIN_ROWS:
                raise ValueError
            if labels is None:
                return keys
            if not np.array_equal(context["keep"], selected):
                raise ValueError
            return (keys, *(context[k] for k in ("pid", "order", "qid", "y", "fold")),
                    *(arrays[k][selected].astype(float) for k in ("dur", "WLM_ALL", "VG_VIT")))
        except (AssertionError, OSError, ValueError, KeyError, IndexError, TypeError, csv.Error,
                BadZipFile, OverflowError):
            raise ValueError("E1 input validation failed: expected aligned development table, "
                             "five frozen folds and, for a run, complete E1 labels") from None
        finally:
            if isinstance(context.get("T"), np.lib.npyio.NpzFile):
                context["T"].close()


def normalized(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def find_archives(directory, stack):
    """Recognize families from archive key prefixes, independently of archive filenames."""
    archives = {}
    for path in sorted(directory.glob("*.npz")):
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("expected a NumPy ZIP archive in the text directory")
        with archive:
            names = {FAMILIES[normalized(key.split("__", 1)[0])] for key in archive.files
                     if normalized(key.split("__", 1)[0]) in FAMILIES}
            if not archive.files and normalized(path.stem) in FAMILIES:
                names.add(FAMILIES[normalized(path.stem)])
        if not names:
            continue
        if len(names) != 1 or names & archives.keys():
            raise ValueError("expected one NPZ archive per E10 text family")
        archives[names.pop()] = (path, stack.enter_context(np.load(path, allow_pickle=False)))
    if archives.keys() != {*TEXT_ARMS, "transcript"}:
        raise ValueError("expected SBERT-Chinese-general-v2, Baichuan13B-base and transcriptions NPZ "
                         f"families, each with {MAIN_ROWS:,} analysis + {WARMUPS:,} warm-up members")
    return archives


def member_indices(archives, keys):
    """Resolve the stem orientation against every table row and all three families."""
    full = set(keys)
    active = {key for key in full if key[2] >= 4}
    people = {key[0] for key in full}
    candidates = {}
    for family, (_, archive) in archives.items():
        if len(archive.files) != MAIN_ROWS + WARMUPS:
            raise ValueError(f"{family}: expected {MAIN_ROWS:,} analysis + {WARMUPS:,} warm-up "
                             f"members for {PEOPLE} participants, found {len(archive.files):,}")
        triples = []
        for key in archive.files:
            match = MEMBER.fullmatch(key.replace("__", "/"))
            if (match is None or FAMILIES.get(normalized(key.split("__", 1)[0])) != family
                    or int(match[1]) != int(match[2])):
                raise ValueError(f"{family}: invalid member path or participant directory")
            triples.append(tuple(map(int, match.groups()[1:])))
        candidates[family] = {}
        for swap in (False, True):
            mapping = {(p, q, o) if swap else (p, o, q): key
                       for (p, o, q), key in zip(triples, archive.files)}
            warm = {(p, q) for p, _, q in mapping if 1 <= q <= 3}
            if (len(mapping) == len(triples) and full <= mapping.keys()
                    and {k for k in mapping if k[2] >= 4} == active
                    and warm == {(p, q) for p in people for q in (1, 2, 3)}):
                candidates[family][swap] = mapping
    common = set.intersection(*(set(options) for options in candidates.values()))
    if len(common) != 1:
        raise ValueError("member stems do not define a unique shared order/question mapping "
                         "with one member per table row and three warm-ups per person")
    swap = common.pop()
    return {name: options[swap] for name, options in candidates.items()}, swap


def member_text(raw):
    """Decode bytes as UTF-8 (with optional BOM), BOM-marked UTF-16, or GB18030."""
    if raw.ndim != 1 or raw.dtype != np.uint8:
        raise ValueError("expected a one-dimensional uint8 archive member")
    payload = raw.tobytes()
    try:
        if payload.startswith((b"\xff\xfe", b"\xfe\xff")):
            decoded = payload.decode("utf-16")
        else:
            try:
                decoded = payload.decode("utf-8-sig")
            except UnicodeDecodeError:
                decoded = payload.decode("gb18030")
    except UnicodeDecodeError:
        raise ValueError("could not decode an archive member") from None
    if "\x00" in decoded:
        raise ValueError("unexpected NUL in a decoded archive member")
    return decoded


def csv_rows(text, delimiter):
    return [row for row in csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
            if len(row) > 1 or (row and row[0].strip())]


def numeric_cell(cell):
    return float(cell) if cell.strip().lower() not in {"", "na", "n/a", "null", "none"} else np.nan


def numeric(cell):
    try:
        numeric_cell(cell)
    except ValueError:
        return False
    return True


def embedding(text):
    """Try comma CSV, tab, semicolon, then whitespace. Accept one numeric row,
    a rectangular matrix, a named header, or an exported zero-based column header.
    Remove an explicitly marked row index only after checking its values.
    """
    for delimiter in (",", "\t", ";", None):
        try:
            rows = (csv_rows(text, delimiter) if delimiter is not None
                    else [line.split() for line in text.splitlines() if line.strip()])
            if not rows or any(len(row) != len(rows[0]) for row in rows):
                continue
            head = [cell.strip() for cell in rows[0]]
            columns = head[1:]
            index_header = (head[0].lower() in {"index", "unnamed: 0"}
                            or (not head[0] and (all(cell and not numeric(cell) for cell in columns)
                                                or columns == [str(i) for i in range(len(columns))])))
            indexed = len(rows) > 1 and len(head) > 1 and index_header
            names = head[1:] if indexed else head
            named = all(cell and not numeric(cell) for cell in names)
            numbered = len(names) > 1 and names == [str(i) for i in range(len(names))]
            if len(rows) > 1 and (indexed or named or numbered):
                rows = rows[1:]
            if indexed:
                if any(numeric_cell(row[0]) != i for i, row in enumerate(rows)):
                    continue
                rows = [row[1:] for row in rows]
            try:
                values = np.asarray(rows, dtype=float)
            except ValueError:
                values = np.array([[numeric_cell(cell) for cell in row] for row in rows])
            return values[0] if len(values) == 1 else values
        except (ValueError, csv.Error, OverflowError):
            continue
    raise ValueError("could not parse a numeric embedding CSV with the supported fallbacks")


def transcript_count(text):
    """Count Unicode characters including internal spaces and punctuation.

    Use a named text column if present, otherwise a one-column CSV or the one
    text column beside numeric fields. Fall back to raw lines for unquoted prose.
    Outer whitespace and record separators are excluded.
    """
    headings = {"transcription", "transcriptions", "transcript", "text", "sentence", "content",
                "转录", "转写", "文本", "文字", "内容"}
    options = []
    single_column = None
    for separator in (",", "\t", ";"):
        try:
            rows = csv_rows(text, separator)
        except csv.Error:
            continue
        if not rows or any(len(row) != len(rows[0]) for row in rows):
            continue
        named = [i for i, cell in enumerate(rows[0]) if cell.strip().lower() in headings]
        if len(named) == 1:
            return sum(len(row[named[0]].strip()) for row in rows[1:])
        if len(named) > 1:
            raise ValueError("ambiguous named transcript columns")
        if len(rows[0]) > 1:
            prose = [i for i, column in enumerate(zip(*rows)) if any(not numeric(c) for c in column)]
            if len(prose) == 1:
                options.append(sum(len(row[prose[0]].strip()) for row in rows))
        elif separator == ",":
            single_column = sum(len(row[0].strip()) for row in rows)
    if options:
        if len(set(options)) != 1:
            raise ValueError("ambiguous transcript column without a header")
        return options[0]
    if single_column is not None:
        return single_column
    return sum(len(line.strip()) for line in text.splitlines())


def load_text(archives, indices, keys, inspect=False):
    samples = []
    features = {name: [] for name in TEXT_ARMS}
    chars = []
    for key in keys:
        sample = {}
        for family, (_, archive) in archives.items():
            try:
                raw = archive[indices[family][key]]
                decoded = member_text(raw)
                if family == "transcript":
                    count = transcript_count(decoded)
                    chars.append(count)
                    sample[family] = dict(shape=list(raw.shape), dtype=str(raw.dtype), character_count=count)
                else:
                    parsed = embedding(decoded)
                    sample[family] = dict(shape=list(parsed.shape), dtype=str(parsed.dtype))
                    if parsed.ndim == 2 and family == "T_s" and parsed.shape[1] == 1:
                        parsed = parsed[:, 0]
                    if parsed.ndim == 2:
                        if family != "T_b":
                            raise ValueError("SBERT member must contain one vector")
                        # Missing coordinates are propagated to the training-only imputer.
                        with np.errstate(invalid="ignore", over="ignore"):
                            parsed = parsed.mean(axis=0)
                    features[family].append(parsed)
            except (OSError, ValueError, BadZipFile):
                raise ValueError(f"could not read or parse a {family} member using the supported formats") from None
        if inspect:
            samples.append(sample)
    if inspect:
        return samples
    try:
        return np.asarray(chars, dtype=float), {k: np.stack(v) for k, v in features.items()}
    except ValueError:
        raise ValueError("inconsistent embedding dimensions within a text family") from None


def validate(table):
    n = len(table.pid)
    if not n or any(x.shape != (n,) for x in
                    (table.pid, table.order, table.qid, table.y, table.fold, table.duration, table.chars)):
        raise ValueError("expected nonempty, aligned E10 row arrays")
    if not np.array_equal(np.unique(table.fold), np.arange(5)) or not np.isin(table.qid, QUESTIONS).all():
        raise ValueError("expected five frozen development folds and analysis questions 4–24")
    if len(np.unique(np.column_stack((table.pid, table.fold)), axis=0)) != len(np.unique(table.pid)):
        raise ValueError("a participant spans more than one outer fold")
    if table.features.keys() != {"A", "V", *TEXT_ARMS} or any(
            x.ndim != 2 or x.shape[0] != n or not x.shape[1] for x in table.features.values()):
        raise ValueError("expected four aligned, nonempty E10 feature blocks")


def fold_splits(table):
    for f in np.unique(table.fold):
        train, test = np.flatnonzero(table.fold != f), np.flatnonzero(table.fold == f)
        inner = [(train[a], train[b]) for a, b in
                 GroupKFold(3).split(train, groups=table.pid[train])]
        yield int(f), inner, (train, test)


def nuisance(table, train, test):
    rows = (train, test)
    duration = e9.log_duration(table.duration)
    d, c, o = [e9.spline(x[train], x[test]) for x in (duration, table.chars, table.order)]
    return tuple(np.column_stack((di, ci, table.qid[r, None] == QUESTIONS, oi))
                 for r, di, ci, oi in zip(rows, d, c, o))


def design(table, blocks, train, test, donor=None):
    pairs = []
    for block in blocks:
        if block == "N":
            pairs.append(nuisance(table, train, test))
        else:
            x = table.features[block]
            pairs.append((x[train], x[test]) if donor is None or block not in TEXT_ARMS
                         else (x[donor[train]], x[donor[test]]))
    return e9.preprocess(*(np.hstack(part) for part in zip(*pairs)))


def _fit_logits_torch(x_train, y_train, x_test, c):
    """Same convex objective as sklearn's lbfgs L2 logistic regression (C * sum log-loss + 0.5 ||w||^2, free intercept),
    solved with float64 L-BFGS on the GPU. Execution backend only; validated against sklearn (see tools/validate_e10_solver.py)."""
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xa = torch.as_tensor(np.asarray(x_train), dtype=torch.float64, device=dev)
    xb = torch.as_tensor(np.asarray(x_test), dtype=torch.float64, device=dev)
    ya = torch.as_tensor(np.asarray(y_train), dtype=torch.float64, device=dev)
    w = torch.zeros(xa.shape[1], dtype=torch.float64, device=dev, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=10000, tolerance_grad=TORCH_TOL, tolerance_change=1e-14,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = xa @ w + b
        loss = c * (torch.nn.functional.softplus(z) - ya * z).sum() + 0.5 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        gnorm = max(float(w.grad.abs().max()), float(b.grad.abs().max()))
        if not np.isfinite(gnorm) or gnorm > 1e-5:
            raise ValueError("E10 logistic regression failed to converge")
        return (xb @ w + b).cpu().numpy()


def fit_logits(x_train, y_train, x_test, c):
    if np.unique(y_train).size != 2:
        raise ValueError("both labels are required in every model fitting partition")
    if SOLVER == "torch":
        return _fit_logits_torch(x_train, y_train, x_test, c)
    model = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, tol=1e-7)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            model.fit(x_train, y_train)
        except ConvergenceWarning:
            raise ValueError("E10 logistic regression failed to converge") from None
    return model.decision_function(x_test)


def fit_arm_fold(table, blocks, inner, outer, donors=None):
    inner_logits = np.empty((len(CS), len(table.y)))
    losses = np.zeros(len(CS))
    for i, (a, b) in enumerate(inner):
        x_a, x_b = design(table, blocks, a, b, None if donors is None else donors[i])
        for j, c in enumerate(CS):
            logits = fit_logits(x_a, table.y[a], x_b, c)
            inner_logits[j, b] = logits
            losses[j] += np.logaddexp(0.0, np.where(table.y[b] == 1, -logits, logits)).mean()
    # Ascending grid and first minimum prefer stronger regularization on exact ties.
    best = int(np.argmin(losses))
    train, test = outer
    x_a, x_b = design(table, blocks, train, test, None if donors is None else donors[-1])
    logits = fit_logits(x_a, table.y[train], x_b, CS[best])
    return logits, inner_logits[best, train], CS[best]


def shuffle_cells(table, *partitions):
    """Keep donor and recipient in the same fitting partition, outer fold and question."""
    cells = []
    for partition in partitions:
        strata = np.column_stack((table.fold[partition], table.qid[partition]))
        for fold, question in np.unique(strata, axis=0):
            cells.append(partition[(strata[:, 0] == fold) & (strata[:, 1] == question)])
    return cells


def shuffled_donors(table, cells, rng):
    """Uniform permutation across a cell's participants, allowing chance fixed points.

    E1 also permits fixed points. Forcing their removal creates a negative label
    association when the class marginal in a cell is held fixed.
    """
    donors = np.arange(len(table.pid))
    for rows in cells:
        donors[rows] = rng.permutation(rows)
    return donors


def models(table):
    arms = {name: (name,) for name in ("N", *TEXT_ARMS, "A", "V")}
    arms["N+A"] = ("N", "A")
    for name in TEXT_ARMS:
        for blocks in (("N", name), ("N", name, "A"), ("N", name, "A", "V")):
            arms["+".join(blocks)] = blocks
    scores = {name: np.empty(len(table.y)) for name in
              (*arms, *(f"{name}+A_sum" for name in TEXT_ARMS))}
    selected = {name: [] for name in arms}
    splits = list(fold_splits(table))
    # Fits are independent and deterministic; they run in parallel without changing any value or any random draw.
    jobs = Parallel(n_jobs=N_JOBS, max_nbytes="1M")
    tasks = [(i, name) for i in range(len(splits)) for name in arms]
    fits = jobs(delayed(fit_arm_fold)(table, arms[name], splits[i][1], splits[i][2]) for i, name in tasks)
    fitted = {task: fit for task, fit in zip(tasks, fits)}
    for i, (_, inner, outer) in enumerate(splits):
        _, test = outer
        scaled = {}
        for name in arms:
            logits, oof, c = fitted[(i, name)]
            scores[name][test] = logits
            selected[name].append(c)
            if name in (*TEXT_ARMS, "A"):
                scaled[name] = logits / max(oof.std(), 1e-6)
        for name in TEXT_ARMS:
            scores[f"{name}+A_sum"][test] = scaled[name] + scaled["A"]

    # Outer donors are shared by every outer model. Inner permutations are drawn
    # separately within each fitting and validation partition to prevent crossover.
    global_cells = shuffle_cells(table, np.arange(len(table.y)))
    inner_cells = [[shuffle_cells(table, a, b) for a, b in inner] for _, inner, _ in splits]
    rng = np.random.default_rng(SEED)
    controls = {name: np.empty((len(table.y), PERMUTATIONS)) for name in TEXT_ARMS}
    control_cs = {name: np.zeros((len(splits), len(CS)), dtype=int) for name in TEXT_ARMS}
    donor_sets = {}
    for perm in range(PERMUTATIONS):  # same random-number consumption order as the serial implementation
        full_donors = shuffled_donors(table, global_cells, rng)
        for i in range(len(splits)):
            donor_sets[(perm, i)] = [shuffled_donors(table, cells, rng) for cells in inner_cells[i]] + [full_donors]
    ctasks = [(perm, i, name) for perm in range(PERMUTATIONS) for i in range(len(splits)) for name in TEXT_ARMS]
    cfits = jobs(delayed(fit_arm_fold)(table, ("N", name), splits[i][1], splits[i][2], donor_sets[(perm, i)])
                 for perm, i, name in ctasks)
    for (perm, i, name), (logits, _, c) in zip(ctasks, cfits):
        controls[name][splits[i][2][1], perm] = logits
        control_cs[name][i, CS.index(c)] += 1
    return scores, selected, controls, {name: counts.tolist() for name, counts in control_cs.items()}


def cluster_draws(pid):
    """E9 participant sampling, represented by participant multiplicities."""
    _, cluster = np.unique(pid, return_inverse=True)
    n_people = int(cluster.max()) + 1
    rng = np.random.default_rng(SEED)
    multiplicities = np.ones((BOOT_DRAWS + 1, n_people), dtype=int)
    for draw in multiplicities[1:]:
        draw[:] = np.bincount(rng.integers(n_people, size=n_people), minlength=n_people)
    return cluster, multiplicities


def brier_by_draw(y, logits, cluster, draws):
    n = draws.shape[1]
    sums = np.bincount(cluster, weights=(expit(logits) - y) ** 2, minlength=n)
    return e9.divide(draws @ sums, draws @ np.bincount(cluster, minlength=n))


def calibration_by_draw(y, logits, cluster, draws):
    """Unpenalized logistic calibration slope with intercept and cluster weights.

    Draws with constant scores, a single class, separation, or an unidentified
    fit are undefined. Rescale scores for the optimization and undo the scale.
    """
    out = np.full(len(draws), np.nan)
    sd = logits.std()
    if sd <= 1e-12 or np.unique(y).size < 2:
        return out
    x = (logits - logits.mean()) / sd
    x2 = x ** 2
    max_x = np.max(np.abs(x))
    positive, negative = y == 1, y == 0
    for start in range(0, len(draws), 128):
        weights = draws[start:start + 128, cluster].astype(float)
        active = weights > 0
        # Disjoint class score ranges imply complete or quasi-complete separation.
        lo_pos = np.min(np.where(active[:, positive], x[positive], np.inf), axis=1)
        hi_pos = np.max(np.where(active[:, positive], x[positive], -np.inf), axis=1)
        lo_neg = np.min(np.where(active[:, negative], x[negative], np.inf), axis=1)
        hi_neg = np.max(np.where(active[:, negative], x[negative], -np.inf), axis=1)
        pending = np.flatnonzero((hi_pos > lo_neg) & (hi_neg > lo_pos))
        weights = weights[pending]
        n_pos = weights[:, positive].sum(axis=1)
        n_neg = weights[:, negative].sum(axis=1)
        intercept = np.log(n_pos / n_neg)
        slope = np.zeros_like(intercept)
        for _ in range(100):
            if not len(pending):
                break
            p = expit(intercept[:, None] + slope[:, None] * x)
            residual = weights * (y - p)
            h = weights * p * (1 - p)
            u, v = residual.sum(axis=1), residual @ x
            a, b, c = h.sum(axis=1), h @ x, h @ x2
            determinant = a * c - b ** 2
            da = e9.divide(c * u - b * v, determinant)
            db = e9.divide(a * v - b * u, determinant)
            step = np.abs(da) + max_x * np.abs(db)
            done = step < 1e-8
            out[start + pending[done]] = slope[done] / sd
            keep = np.isfinite(step) & ~done
            damping = np.maximum(1.0, step[keep] / 2.0)
            intercept = intercept[keep] + da[keep] / damping
            slope = slope[keep] + db[keep] / damping
            pending, weights = pending[keep], weights[keep]
    return out


def evaluate(table, scores, cluster, draws):
    """E9 fixes its metric kernels at two columns, so evaluate scores in pairs."""
    cells = []
    for q, f in np.unique(np.column_stack((table.qid, table.fold)), axis=0):
        rows = (table.qid == q) & (table.fold == f)
        if np.unique(table.y[rows]).size == 2:
            cells.append(rows)
    values = np.empty((len(draws), scores.shape[1], len(METRICS)))
    for first in range(0, scores.shape[1], 2):
        x = scores[:, first:first + 2]
        n = x.shape[1]
        if n == 1:
            x = np.repeat(x, 2, axis=1)
        w, within, coverage = e9.person_metrics(table, x, cluster, draws)
        pooled = e9.weighted_auroc(table.y, x, cluster, draws)
        total, count = np.zeros_like(pooled), np.zeros((len(draws), 1), dtype=int)
        for rows in cells:
            auc = e9.weighted_auroc(table.y[rows], x[rows], cluster[rows], draws)
            valid = np.isfinite(auc[:, :1])
            total += np.where(valid, auc, 0.0)
            count += valid
        question = e9.divide(total, count)
        for j, metric in enumerate((w, within, pooled, question)):
            values[:, first:first + n, j] = metric[:, :n]
        for j in range(n):
            values[:, first + j, 4] = brier_by_draw(table.y, x[:, j], cluster, draws)
            values[:, first + j, 5] = calibration_by_draw(table.y, x[:, j], cluster, draws)
    return values, coverage, len(cells)


def summarize(values, level=0.95):
    valid = values[1:][np.isfinite(values[1:])]
    tail = 50 * (1 - level)
    return dict(estimate=float(values[0]) if np.isfinite(values[0]) else None,
                interval=np.percentile(valid, [tail, 100 - tail]).tolist() if valid.size else None,
                level=level, valid_bootstrap_draws=int(valid.size))


def identification(table, cluster, draws):
    """Closed-set identity probe, with a different question in gallery and query."""
    result = {}
    n = draws.shape[1]
    sample_size = draws @ np.bincount(cluster, minlength=n)
    for name in TEXT_ARMS:
        x = table.features[name]
        hit, chance = np.empty(len(x)), np.empty(len(x))
        for f in np.unique(table.fold):
            in_fold = table.fold == f
            for q in np.unique(table.qid[in_fold]):
                query = in_fold & (table.qid == q)
                gallery = in_fold & (table.qid != q)
                candidates = np.unique(table.pid[gallery])
                if not len(candidates):
                    raise ValueError("the identification probe requires a different-question gallery")
                a, b = e9.preprocess(x[gallery], x[query])
                nearest = cdist(b, a, metric="sqeuclidean").argmin(axis=1)
                hit[query] = table.pid[gallery][nearest] == table.pid[query]
                chance[query] = np.isin(table.pid[query], candidates) / len(candidates)
        accuracy, expected = [e9.divide(draws @ np.bincount(cluster, weights=v, minlength=n), sample_size)
                              for v in (hit, chance)]
        difference = summarize(accuracy - expected)
        result[name] = dict(accuracy=summarize(accuracy), chance=summarize(expected),
                            accuracy_minus_chance=difference,
                            above_chance=(difference["interval"] is not None
                                          and difference["interval"][0] > 0))
    return result


def mean_control(values):
    """Equal-weight metric mean across permutations inside each participant draw."""
    return values.mean(axis=1)


def gate(metrics, identity):
    hypotheses = {}
    for name in TEXT_ARMS:
        h1 = summarize(metrics[f"N+{name}"][:, 0] - metrics["N"][:, 0], level=0.975)
        h2 = summarize(metrics[f"N+{name}+A"][:, 0] - metrics["N+A"][:, 0])
        h3 = summarize(metrics[f"N+{name}_shuffled"][:, 0] - metrics["N"][:, 0])
        h1_pass = (h1["interval"] is not None and h1["estimate"] is not None
                   and h1["interval"][0] > 0 and h1["estimate"] >= 0.02)
        h2_pass = h2["interval"] is not None and h2["interval"][0] > 0
        h3_pass = None if h3["estimate"] is None else abs(h3["estimate"]) <= 0.01
        if h1_pass and h3_pass is False:
            status = "participant_specific_lexical_cue"
        elif h1_pass and (identity[name]["above_chance"] or h3_pass is None):
            status = "shortcut_review_required"
        elif h1_pass:
            status = "candidate_requires_SEUMLD_replication"
        elif h1["interval"] is not None and h1["interval"][1] < 0.02:
            status = "practical_increment_excluded"
        else:
            status = "inconclusive"
        hypotheses[name] = dict(H1=dict(passes=h1_pass, W_difference=h1),
                                H2=dict(passes=h2_pass, W_difference=h2),
                                H3=dict(passes=h3_pass, W_difference=h3), status=status)
    return dict(families=hypotheses, text_branch_closed=all(
        h["status"] == "practical_increment_excluded" for h in hypotheses.values()))


def run(table):
    validate(table)
    with threadpool_limits(limits=1):
        scores, chosen, controls, control_cs = models(table)
        cluster, draws = cluster_draws(table.pid)
        evaluated, coverage, question_cells = evaluate(table, np.column_stack(list(scores.values())),
                                                        cluster, draws)
        metrics = {name: evaluated[:, i] for i, name in enumerate(scores)}
        for name, perm_scores in controls.items():
            perm_metrics, _, _ = evaluate(table, perm_scores, cluster, draws)
            metrics[f"N+{name}_shuffled"] = mean_control(perm_metrics)
        identity = identification(table, cluster, draws)

    pairs = [("N+A", "N")]
    for name in TEXT_ARMS:
        pairs.extend(((f"N+{name}", "N"), (f"N+{name}+A", "N+A"),
                      (f"N+{name}+A+V", f"N+{name}+A"),
                      (f"N+{name}_shuffled", "N"), (f"N+{name}", f"N+{name}_shuffled")))

    def describe(values):
        return {metric: summarize(values[:, j]) for j, metric in enumerate(METRICS)}

    return dict(arms={name: describe(values) for name, values in metrics.items()},
                paired={f"{a} - {b}": describe(metrics[a] - metrics[b]) for a, b in pairs},
                chosen_C_by_fold=chosen, shuffle_C_counts_by_fold_and_grid=control_cs,
                pair_coverage=coverage, mixed_question_fold_cells=question_cells,
                identification=identity, hypotheses=gate(metrics, identity))


def manifest(args, table, archives, swap):
    protocol = Path(__file__).parent.parent / "12_E10_TEXT_ACOUSTIC_PROTOCOL_FROZEN.md"
    files = (Path(__file__), Path(e9.__file__), e9.E1, protocol)
    return dict(experiment="E10", date_utc=datetime.now(timezone.utc).isoformat(),
                git_commit=args.git_commit, dataset="MDPE development, E1 table and E10 text release",
                text_dataset_version=args.text_dir.name, label_revision="NOT VERIFIED",
                table_sha256=e9.sha256(args.table), split_sha256=e9.sha256(args.split),
                code_and_protocol_sha256={p.name: e9.sha256(p) for p in files},
                text_archive_sha256={name: e9.sha256(p) for name, (p, _) in archives.items()},
                rows=len(table.y), participants=len(np.unique(table.pid)),
                outer_development_folds=np.unique(table.fold).tolist(),
                member_stem="participant-question-order" if swap else "participant-order-question",
                output_directory=str(args.output.parent),
                model="L2 logistic regression with intercept, lbfgs", C_grid=CS,
                inner_selection="GroupKFold(3), mean validation log loss, ties favor smaller C",
                preprocessing="E9 linear hinges at train quartiles for log duration, character count "
                "and order; question one-hot; training median imputation, constant column removal "
                "and standardization; Baichuan token means when parsed as a matrix",
                bootstrap_draws=BOOT_DRAWS, bootstrap_seed=SEED,
                permutations=PERMUTATIONS, permutation_seed=SEED,
                quota_used=False, reserve_loaded=False, warmups_excluded=True,
                python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                hardware=dict(cpu=platform.processor() or platform.machine(), threads=1),
                notes=["Bootstrap conditions on OOF fits. Question-fold AUROC weights mixed cells equally.",
                       "Shuffled text is mapped within question and frozen fold across participants. "
                       "Uniform permutations allow chance fixed points. Inner training and validation "
                       "use separate donor pools.",
                       "Score fusion is the E1 equal-weight sum of logits divided by training inner-OOF SD. "
                       "Brier uses its implied sigmoid probabilities. Calibration slope is descriptive.",
                       "H1 uses two-sided 97.5% percentile intervals for two-family Bonferroni coverage. "
                       "H3 applies the 0.01 tolerance to the estimated mean difference.",
                       "Identification is a same-fold, different-question, closed-set 1-NN probe. "
                       "An accuracy excess flags identity information for review of shortcut dominance."])


def self_test():
    rng = np.random.default_rng(SYNTHETIC_SEED)
    people, questions = 60, 6
    p = np.arange(101, 101 + people)
    person_fold = np.arange(people) % 5
    pid = np.repeat(p, questions)
    qid = np.tile(np.arange(4, 4 + questions), people)
    labels = np.empty((people, questions), dtype=int)
    # Complementary labels within each fold balance out the nuisance covariates.
    for f in range(5):
        for a, b in np.flatnonzero(person_fold == f).reshape(-1, 2):
            labels[a] = rng.permutation([0, 0, 0, 1, 1, 1])
            labels[b] = 1 - labels[a]
    y = labels.ravel()
    noisy_signal = rng.normal(0, 0.65, (len(y), 3))
    noisy_signal[:, 0] += 2.2 * y
    lexical_offset = np.repeat(rng.normal(0, 6, (people, 8)), questions, axis=0)
    lexical_offset += rng.normal(0, 0.02, lexical_offset.shape)
    table = Table(pid, qid.copy(), qid, y, np.repeat(person_fold, questions), np.full(len(y), 4.0),
                  np.full(len(y), 42.0), dict(T_s=noisy_signal, T_b=lexical_offset,
                                              A=rng.normal(size=(len(y), 3)),
                                              V=rng.normal(size=(len(y), 3))))
    result = run(table)
    hypotheses = result["hypotheses"]["families"]
    identity = result["identification"]
    report = dict(synthetic_seed=SYNTHETIC_SEED, bootstrap_draws=BOOT_DRAWS,
                  permutations=PERMUTATIONS, planted_text_signal=hypotheses["T_s"],
                  planted_lexical_offset=hypotheses["T_b"], identification=identity)
    if not (hypotheses["T_s"]["H1"]["passes"] and not hypotheses["T_b"]["H1"]["passes"]
            and all(h["H3"]["passes"] for h in hypotheses.values())
            and identity["T_b"]["above_chance"] and not identity["T_s"]["above_chance"]):
        raise RuntimeError("synthetic E10 assertion failed: " + json.dumps(report, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("table", "split", "text_dir", "labels", "output"):
        parser.add_argument(name, type=Path, nargs="?")
    parser.add_argument("--git-commit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    inputs = (args.table, args.split, args.text_dir)
    production = (args.labels, args.output, args.git_commit)
    if args.self_test:
        if any(x is not None for x in (*inputs, *production)):
            parser.error("--self-test takes no additional arguments")
        print(json.dumps(self_test(), indent=2, allow_nan=False))
        return
    if not all(inputs) or (any(production) if args.inspect else not all(production)):
        parser.error("expected TABLE.npz SPLIT.csv TEXT_DIR and either --inspect or "
                     "LABELS_DIR OUTPUT.json --git-commit HASH")
    if args.output is not None and args.output.exists():
        parser.error("output already exists")
    try:
        keys = e1_inputs(args.table, args.split)
        selected = [key for key in keys if key[2] >= 4]
        with ExitStack() as stack:
            archives = find_archives(args.text_dir, stack)
            indices, swap = member_indices(archives, keys)
            if args.inspect:
                print(json.dumps(load_text(archives, indices, selected[:3], inspect=True),
                                 indent=2, allow_nan=False))
                return
            loaded_keys, pid, order, qid, y, fold, duration, audio, video = e1_inputs(*inputs[:2], args.labels)
            if keys != loaded_keys:
                raise ValueError("E1 table row keys changed while loading")
            chars, features = load_text(archives, indices, selected)
            table = Table(pid, order, qid, y, fold, duration, chars, dict(A=audio, V=video, **features))
            provenance = manifest(args, table, archives, swap)
        result = run(table)
        e9.write_output(args.output, dict(manifest=provenance, **result))
    except FileExistsError:
        parser.error("output already exists")
    except (OSError, BadZipFile):
        parser.error("could not read an E10 input or write the output")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
