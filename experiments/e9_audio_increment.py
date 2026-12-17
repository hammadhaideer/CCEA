"""E9 nested development-fold diagnostic of the WavLM ranking increment.

Run with TABLE.npz SPLIT.csv LABELS_DIR OUTPUT.json --git-commit HASH,
or --self-test for two synthetic scenarios. OUTPUT.json must be a new file.
"""

import argparse
import ast
from contextlib import ExitStack
import csv
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


E1 = Path(__file__).with_name("mdpe_dev_experiment.py")
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
QUARTILES = (0.25, 0.50, 0.75)
INNER_FOLDS = 3
BOOT_DRAWS = 2000
BOOT_SEED = 20261201
SYNTHETIC_SEED = 20261202
MAX_DURATION_RATIO = 1.2
WAVLM_DIM = 1536
ARMS = ("N", "F")
METRICS = (
    "duration_matched_within_person_auroc", "within_person_auroc",
    "pooled_auroc", "same_question_same_fold_auroc",
)


@dataclass(frozen=True)
class Table:
    pid: np.ndarray
    order: np.ndarray
    qid: np.ndarray
    y: np.ndarray
    fold: np.ndarray
    duration: np.ndarray
    wavlm: np.ndarray


def load_e1(table, split, labdir):
    """Execute E1's input block (T through fold) without its experiments."""
    tree = ast.parse(E1.read_bytes(), filename=str(E1))
    assignments = {
        node.targets[0].id: index
        for index, node in enumerate(tree.body)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    block = ast.Module(body=tree.body[assignments["T"]:assignments["fold"] + 1],
                       type_ignores=[])
    code = compile(block, str(E1), "exec", optimize=0)
    try:
        with ExitStack() as stack:
            def managed_open(*args, **kwargs):
                return stack.enter_context(open(*args, **kwargs))

            context = dict(np=np, csv=csv, open=managed_open, split=split,
                           labdir=labdir, table=managed_open(table, "rb"))
            try:
                exec(code, context)
                keep = context["keep"]
                arrays = context["T"]
                return Table(*(context[key] for key in ("pid", "order", "qid", "y", "fold")),
                             arrays["dur"][keep].astype(float),
                             arrays["WLM_ALL"][keep].astype(float))
            finally:
                close_table = getattr(context.get("T"), "close", None)
                if close_table is not None:
                    close_table()
    except AssertionError:
        raise ValueError("E1 rejected a non-development participant in the input table") from None
    except (OSError, ValueError, KeyError, IndexError, TypeError, csv.Error):
        raise ValueError("could not load the E1 table, split or development labels") from None


def validate(table):
    n = len(table.y)
    if not n or any(x.shape != (n,) for x in
                    (table.pid, table.order, table.qid, table.y, table.fold, table.duration)):
        raise ValueError("expected nonempty aligned E1 row metadata")
    if table.wavlm.shape != (n, WAVLM_DIM):
        raise ValueError("expected WLM_ALL with 1,536 coordinates per row")
    if not np.isin(table.qid, np.arange(4, 25)).all():
        raise ValueError("E1-selected rows contain question IDs outside the E9 range 4–24")
    if np.unique(table.fold).size != 5 or (table.fold < 0).any():
        raise ValueError("expected five frozen development folds")
    if len(np.unique(np.column_stack((table.pid, table.fold)), axis=0)) != len(np.unique(table.pid)):
        raise ValueError("a participant spans more than one frozen fold")


def log_duration(duration):
    valid = np.isfinite(duration) & (duration > 0)
    return np.log(duration, where=valid, out=np.full(duration.shape, np.nan))


def spline(train, test):
    """Linear hinges on training quartiles, with separate fits for duration and order."""
    finite = train[np.isfinite(train)]
    knots = np.quantile(finite, QUARTILES) if finite.size else np.full(3, np.nan)
    return tuple(np.column_stack((x, np.maximum(x[:, None] - knots, 0.0)))
                 for x in (train, test))


def design_matrices(table, log_d, train, test):
    duration = spline(log_d[train], log_d[test])
    order = spline(table.order[train], table.order[test])
    return tuple(np.column_stack((d, table.qid[rows, None] == np.arange(4, 25),
                                  o, table.wavlm[rows]))
                 for d, o, rows in zip(duration, order, (train, test)))


def preprocess(train, test):
    finite = np.isfinite(train)
    observed = finite.any(axis=0)
    train, test, finite = train[:, observed], test[:, observed], finite[:, observed]
    medians = np.nanmedian(np.where(finite, train, np.nan), axis=0)
    train = np.where(finite, train, medians)
    test = np.where(np.isfinite(test), test, medians)
    varies = np.any(train != train[0], axis=0)
    if not varies.any():
        # A zero coordinate lets sklearn fit the intercept-only model.
        return np.zeros((len(train), 1)), np.zeros((len(test), 1))
    train, test = train[:, varies], test[:, varies]
    scaler = StandardScaler().fit(train)
    return scaler.transform(train), scaler.transform(test)


def fit_scores(x_train, y_train, x_test, lam):
    if len(np.unique(y_train)) != 2:
        raise ValueError("both labels are required in every fitting split")
    model = LogisticRegression(C=1.0 / (lam * len(y_train)), solver="lbfgs",
                               max_iter=2000, tol=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            model.fit(x_train, y_train)
        except ConvergenceWarning:
            raise ValueError("ridge logistic optimization failed to converge") from None
    return model.decision_function(x_test)


def arm_matrices(train, test):
    return (preprocess(train[:, :-WAVLM_DIM], test[:, :-WAVLM_DIM]),
            preprocess(train, test))


def out_of_fold(table):
    log_d = log_duration(table.duration)
    scores = np.empty((len(table.y), len(ARMS)))
    selected = {}
    for fold in np.unique(table.fold):
        train = np.flatnonzero(table.fold != fold)
        test = np.flatnonzero(table.fold == fold)
        groups = table.pid[train]
        losses = np.zeros((len(ARMS), len(LAMBDAS)))
        for subtrain, val in GroupKFold(INNER_FOLDS).split(train, groups=groups):
            a, b = train[subtrain], train[val]
            for arm, (x_train, x_val) in enumerate(arm_matrices(*design_matrices(table, log_d, a, b))):
                for i, lam in enumerate(LAMBDAS):
                    logits = fit_scores(x_train, table.y[a], x_val, lam)
                    signed = np.where(table.y[b] == 1, -logits, logits)
                    losses[arm, i] += np.logaddexp(0.0, signed).mean() / INNER_FOLDS

        # The grid is ascending, so search backward to prefer larger lambda on a tie.
        best = [LAMBDAS[len(LAMBDAS) - 1 - i] for i in np.argmin(losses[:, ::-1], axis=1)]
        selected[int(fold)] = dict(zip(ARMS, best))
        for arm, (x_train, x_test) in enumerate(arm_matrices(*design_matrices(table, log_d, train, test))):
            scores[test, arm] = fit_scores(x_train, table.y[train], x_test, best[arm])
    return scores, selected


def divide(numerators, denominators):
    return np.divide(numerators, denominators, where=denominators > 0,
                     out=np.full(numerators.shape, np.nan))


def person_metrics(table, scores, cluster, multiplicities):
    n_people = multiplicities.shape[1]
    pairs = np.zeros(n_people, dtype=int)
    matched = np.zeros(n_people, dtype=int)
    within = np.zeros((n_people, len(ARMS)))
    restricted = np.zeros_like(within)
    for person in range(n_people):
        rows = np.flatnonzero(cluster == person)
        pos, neg = rows[table.y[rows] == 1], rows[table.y[rows] == 0]
        pairs[person] = len(pos) * len(neg)
        if not pairs[person]:
            continue
        # For positive durations, max <= 1.2 * min is the frozen log-ratio rule.
        d_pos, d_neg = table.duration[pos, None], table.duration[neg]
        low, high = np.minimum(d_pos, d_neg), np.maximum(d_pos, d_neg)
        eligible = (low > 0) & np.isfinite(high) & (high <= MAX_DURATION_RATIO * low)
        matched[person] = np.count_nonzero(eligible)
        higher = scores[pos, None] > scores[neg]
        tied = scores[pos, None] == scores[neg]
        credit = higher + 0.5 * tied
        within[person] = credit.mean(axis=(0, 1))
        if matched[person]:
            restricted[person] = credit[eligible].mean(axis=0)

    return (
        divide(multiplicities @ restricted, (multiplicities @ (matched > 0))[:, None]),
        divide(multiplicities @ within, (multiplicities @ (pairs > 0))[:, None]),
        dict(persons_total=n_people, persons_with_opposite_label_pairs=int(np.count_nonzero(pairs)),
             persons_retained=int(np.count_nonzero(matched)), pairs_total=int(pairs.sum()),
             pairs_retained=int(matched.sum())),
    )


def weighted_auroc(y, scores, cluster, multiplicities):
    """Compute weighted Mann–Whitney AUROC for each shared cluster draw."""
    auc = np.full((len(multiplicities), len(ARMS)), np.nan)
    for arm in range(len(ARMS)):
        order = np.argsort(scores[:, arm], kind="stable")
        ranked = scores[order, arm]
        starts = np.r_[0, np.flatnonzero(ranked[1:] != ranked[:-1]) + 1]
        pos = y[order] == 1
        # Process enough draws at a time for vectorized counting without a large rank matrix.
        for first in range(0, len(multiplicities), 128):
            batch = slice(first, first + 128)
            weights = multiplicities[batch][:, cluster[order]]
            case = np.add.reduceat(weights * pos, starts, axis=1)
            control = np.add.reduceat(weights * ~pos, starts, axis=1)
            credit = (case * (np.cumsum(control, axis=1) - 0.5 * control)).sum(axis=1)
            auc[batch, arm] = divide(credit, case.sum(axis=1) * control.sum(axis=1))
    return auc


def evaluation(table, scores):
    _, cluster = np.unique(table.pid, return_inverse=True)
    n_people = int(cluster.max()) + 1
    rng = np.random.default_rng(BOOT_SEED)
    multiplicities = np.ones((BOOT_DRAWS + 1, n_people), dtype=int)
    for weights in multiplicities[1:]:
        weights[:] = np.bincount(rng.integers(n_people, size=n_people), minlength=n_people)

    matched, within, coverage = person_metrics(table, scores, cluster, multiplicities)
    pooled = weighted_auroc(table.y, scores, cluster, multiplicities)
    question_total, question_count = np.zeros_like(pooled), np.zeros(len(pooled), dtype=int)
    cells = np.column_stack((table.qid, table.fold))
    for question, fold in np.unique(cells, axis=0):
        rows = (table.qid == question) & (table.fold == fold)
        if len(np.unique(table.y[rows])) < 2:
            continue
        auc = weighted_auroc(table.y[rows], scores[rows], cluster[rows], multiplicities)
        eligible = np.isfinite(auc[:, 0])
        question_total[eligible] += auc[eligible]
        question_count += eligible
    question_fold = divide(question_total, question_count[:, None])

    def summary(values):
        valid = values[1:][np.isfinite(values[1:])]
        return dict(estimate=float(values[0]) if np.isfinite(values[0]) else None,
                    ci95=np.percentile(valid, [2.5, 97.5]).tolist() if valid.size else None,
                    valid_bootstrap_draws=int(valid.size))

    outcomes = {}
    for name, auc in zip(METRICS, (matched, within, pooled, question_fold)):
        outcomes[name] = {arm: summary(auc[:, i]) for i, arm in enumerate(ARMS)}
        outcomes[name]["F_minus_N"] = summary(auc[:, 1] - auc[:, 0])
    return dict(metrics=outcomes, pair_coverage=coverage,
                mixed_question_fold_cells=int(question_count[0]))


def run(table):
    validate(table)
    with threadpool_limits(limits=1, user_api="blas"):
        scores, selected = out_of_fold(table)
        result = evaluation(table, scores)
    result["selected_lambda_by_fold"] = selected
    return result


def sha256(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(args, table):
    script = Path(__file__)
    return dict(
        experiment="E9", date_utc=datetime.now(timezone.utc).isoformat(),
        git_commit=args.git_commit, dataset="MDPE development",
        dataset_version="E1 table; E1 protocol specifies corrected label revision 92a49006",
        table_sha256=sha256(args.table), split_sha256=sha256(args.split),
        code_sha256={p.name: sha256(p) for p in (script, E1)},
        n_rows=len(table.y), n_participants=len(np.unique(table.pid)),
        folds=np.unique(table.fold).tolist(), output_directory=str(args.output.parent),
        model="L2 logistic with intercept, lbfgs", lambda_grid=LAMBDAS,
        inner_selection="3 participant-grouped folds; mean log-loss; ties favor larger lambda",
        preprocessing="training quartile linear hinges on log-duration and order, question "
        "one-hot, median imputation, constant-column removal, standardization",
        n_bootstrap=BOOT_DRAWS, bootstrap_seed=BOOT_SEED,
        notes="Percentile CIs condition on fixed OOF scores. Nonpositive/nonfinite durations "
        "are missing and ineligible for duration matching. Same-question/same-fold AUROC "
        "weights each mixed question-fold cell equally; unsupported metrics are null.",
        python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
        hardware=dict(cpu=platform.processor() or platform.machine(), blas_threads=1),
    )


def write_output(path, result):
    payload = json.dumps(result, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


def self_test():
    rng = np.random.default_rng(SYNTHETIC_SEED)
    n_people, n_questions = 100, 21
    pid = np.repeat(np.arange(n_people), n_questions)
    order = np.tile(np.arange(4, 25), n_people)
    qid = np.concatenate([rng.permutation(np.arange(4, 25)) for _ in range(n_people)])
    y = np.concatenate([rng.permutation([1] * 9 + [0] * 12) for _ in range(n_people)])
    duration = np.exp(2.0 + rng.normal(0, 0.12, len(y)) + 0.10 * y)
    wavlm = np.zeros((len(y), WAVLM_DIM))
    wavlm[:, :8] = rng.normal(size=(len(y), 8))
    baseline = Table(pid, order, qid, y, pid % 5, duration, wavlm)
    planted_wavlm = wavlm.copy()
    planted_wavlm[:, 0] += 0.30 * y
    cases = {"without_planted_signal": run(baseline),
             "with_planted_signal": run(replace(baseline, wavlm=planted_wavlm))}
    report = {
        case: dict(primary=result["metrics"][METRICS[0]], pair_coverage=result["pair_coverage"])
        for case, result in cases.items()
    }
    null, planted = report.values()
    null_gain = null["primary"]["F_minus_N"]["estimate"]
    planted_gain = planted["primary"]["F_minus_N"]["estimate"]
    if not (abs(null_gain) < 0.03 and planted_gain > 0
            and null["pair_coverage"] == planted["pair_coverage"]
            and 0 < null["pair_coverage"]["pairs_retained"] < n_people * 9 * 12):
        raise RuntimeError(f"synthetic E9 checks failed (null gain {null_gain}, planted gain {planted_gain})")
    return dict(synthetic_seed=SYNTHETIC_SEED, bootstrap_seed=BOOT_SEED,
                n_bootstrap=BOOT_DRAWS, **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("table", "split", "labels", "output"):
        parser.add_argument(name, type=Path, nargs="?")
    parser.add_argument("--git-commit", help="Git commit to record in the manifest")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    paths = (args.table, args.split, args.labels, args.output)
    if args.self_test:
        if any(p is not None for p in paths) or args.git_commit:
            parser.error("--self-test takes no other arguments")
        print(json.dumps(self_test(), indent=2, allow_nan=False))
        return
    if any(p is None for p in paths) or not args.git_commit:
        parser.error("supply TABLE.npz SPLIT.csv LABELS_DIR OUTPUT.json --git-commit HASH")
    if args.output.exists():
        parser.error("output already exists")
    try:
        table = load_e1(args.table, args.split, args.labels)
        result = run(table)
        result["manifest"] = manifest(args, table)
        write_output(args.output, result)
    except FileExistsError:
        parser.error("output already exists")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
