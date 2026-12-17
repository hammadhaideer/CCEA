"""E11-AT-B1, development only. JSON and stdout contain aggregate information."""
import argparse
from contextlib import ExitStack, contextmanager
import csv
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from threading import Timer
import time
import warnings

import joblib
import numpy as np
import scipy
from scipy.linalg import eigh, solve, svd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.spatial.distance import cdist
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from e10_text_acoustic import CS, PEOPLE, Table, find_archives, load_text, member_indices, nuisance
from e9_audio_increment import E1, MAX_DURATION_RATIO, preprocess, sha256


FIT_SEED, CORRUPTION_SEED, BOOT_SEED = 20261124, 20261125, 20261126
LAMBDAS = (0.001, 0.01, 0.1)
QUESTIONS = np.arange(4, 25)
FOLDS = tuple(range(5))
PROTOCOL = Path(__file__).resolve().parents[1] / "16_E11_AT_B1_PROTOCOL_FROZEN.md"
AMENDMENT = PROTOCOL.with_name("16a_E11_PRE_RUN_AMENDMENT.md")
CONVENTIONAL = ("Constant", "D", "N", "A", "T_b", "N+A", "N+T_b", "R", "S", "L", "B")
ARMS = (*CONVENTIONAL, "I", "Z", "G", "H")
RIDGE_BLOCKS = {"D": ("D",), "N": ("N",), "A": ("A",), "T_b": ("T_b",),
                "N+A": ("N", "A"), "N+T_b": ("N", "T_b"), "R": ("N", "T_b", "A")}
ADDITIVE = ("R", "S", "L")
RIVALS = ("N+T_b", "N+A", *ADDITIVE, "B", "I")
MISMATCHES = ("audio_within", "audio_cross", "text_within", "text_cross")
CONTRASTS = ("W_G_minus_chance", *(f"W_G_minus_{arm}" for arm in (*RIVALS, "H", "J")),
             *(f"mismatch_{arm}_{kind}" for arm in ADDITIVE for kind in MISMATCHES),
             "density_G_minus_Z", *(f"Brier_margin_{arm}" for arm in CONVENTIONAL))
STARTS = ((1, .1, .1), (1, 0, 0), (.5, .5, .5))
VAR_BOUNDS = ((1e-4, 100), (0, 100), (0, 100))
TOL = 1e-5


@dataclass(frozen=True)
class Settings:
    """CLI uses the frozen defaults. Synthetic tests may exercise smaller workloads."""
    draws: int = 10000
    mappings: int = 50
    batch: int = 8
    seconds: int = 86400
    permutation_limit: int = 39


class DesignError(ValueError):
    pass


NUMERICAL_ERRORS = (np.linalg.LinAlgError, FloatingPointError, OverflowError)
FIT_ERRORS = (DesignError, *NUMERICAL_ERRORS)


def failure_reason(exc):
    return str(exc) if isinstance(exc, DesignError) else type(exc).__name__


def check_deadline(deadline):
    if time.time() >= deadline:
        raise TimeoutError("24-hour experiment deadline reached")


@contextmanager
def watch_deadline(deadline):
    """Enforce the elapsed cap even inside a noninterruptible native call."""
    check_deadline(deadline)
    timer = Timer(max(0, deadline - time.time()), os._exit, args=(124,))
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


def units(values):
    """Stable grouping in ascending order, with local row indices."""
    order = np.argsort(values, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(values[order])) + 1)


def person_weights(pid):
    _, inverse, counts = np.unique(pid, return_inverse=True, return_counts=True)
    return 1 / (len(counts) * counts[inverse])


def inner_splits(table, train):
    for fit, held in GroupKFold(3).split(train, groups=table.pid[train]):
        yield train[fit], train[held]


def partitions(table, fold, qgroup=None):
    calibration = []
    for other in FOLDS:
        if other == fold:
            continue
        people = np.unique(table.pid[table.fold == other])
        ranked = sorted(people, key=lambda pid: (hashlib.sha256(f"e11cal:{pid}".encode()).digest(), pid))
        calibration.extend(ranked[:len(ranked) // 5])
    future = table.fold == fold
    cal = np.isin(table.pid, calibration)
    held_question = table.qid % 3 == qgroup if qgroup is not None else np.ones(len(future), bool)
    train_question = ~held_question if qgroup is not None else held_question
    rows = tuple(np.flatnonzero(mask) for mask in
                 (~future & ~cal & train_question, cal & train_question, future & held_question))
    people = [set(table.pid[row]) for row in rows]
    if not all(people) or any(people[i] & people[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise DesignError("empty or overlapping fit, calibration or evaluation partitions")
    return rows


def csv_identifier(value):
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise DesignError("invalid CSV identifier") from None
    if not number.is_finite() or number != number.to_integral_value():
        raise DesignError("CSV identifier must be finite and exactly integral")
    return int(number)


def read_table(table_path, split_path, text_dir):
    """Allow-list development keys before reading any feature member."""
    with split_path.open(newline="", encoding="utf-8-sig") as stream:
        dev, declared = [], {}
        for row in csv.DictReader(stream):
            person, partition = csv_identifier(row["participant"]), row["partition"]
            if declared.setdefault(person, partition) != partition:
                raise DesignError("a person is declared in more than one partition")
            if partition == "development":
                dev.append((person, csv_identifier(row["dev_fold"])))
    split = dict(dev)
    if len(split) != PEOPLE or len(split) != len(dev) or set(split.values()) != set(FOLDS):
        raise DesignError("invalid development allow-list or folds")
    with np.load(table_path, allow_pickle=False) as archive, ExitStack() as stack:
        metadata = [archive[name] for name in ("pid", "order", "qid")]
        if not all(a.ndim == 1 and a.shape == metadata[0].shape and np.isfinite(a).all()
                   and (a == a.astype(int)).all() for a in metadata):
            raise DesignError("invalid table metadata")
        all_pid, all_order, all_qid = (a.astype(int, copy=False) for a in metadata)
        if (set(all_pid) != split.keys() or not np.isin(all_qid, np.arange(1, 25)).all()
                or len(set(zip(all_pid, all_order, all_qid))) != len(all_pid)):
            raise DesignError("table metadata is outside the development allow-list or duplicated")
        selected = np.isin(all_qid, QUESTIONS)
        pid, order, qid = all_pid[selected], all_order[selected], all_qid[selected]
        if (len(pid) != PEOPLE * len(QUESTIONS)
                or set(zip(pid, qid)) != {(p, q) for p in split for q in QUESTIONS}
                or len(set(zip(pid, order))) != len(pid)):
            raise DesignError("expected the exact development person-question grid with unique order")
        active = list(zip(pid, order, qid))
        archives = find_archives(text_dir, stack)
        indices, _ = member_indices(archives, list(zip(all_pid, all_order, all_qid)))
        # NPZ decompresses a whole member. Select before converting or passing it on.
        duration = archive["dur"][selected].astype(float)
        audio = archive["WLM_ALL"][selected].astype(float)
        # The E10 decoder initializes both text families. A single placeholder
        # satisfies its unused SBERT output without opening any SBERT member.
        class UnusedSbert:
            def __getitem__(self, _):
                return np.frombuffer(b"0", dtype=np.uint8)

        archives["T_s"] = (archives["T_s"][0], UnusedSbert())
        chars, text = load_text(archives, indices, active)
    if (duration.shape != (len(pid),) or chars.shape != (len(pid),)
            or audio.shape != (len(pid), 1536) or text["T_b"].shape != (len(pid), 5120)):
        raise DesignError("unexpected feature dimensions")
    return Table(pid, order, qid, None, np.array([split[p] for p in pid]),
                 duration, chars, {"A": audio, "T_b": text["T_b"]})


def read_labels(table, directory):
    """Read assignment only for allow-listed development analysis keys."""
    y = np.empty(len(table.pid), dtype=int)
    for rows in units(table.pid):
        allowed = {(table.order[i], table.qid[i]): i for i in rows}
        seen = set()
        with (directory / f"{table.pid[rows[0]]:03d}.csv").open(
                newline="", encoding="utf-8-sig") as stream:
            reader = csv.reader(stream)
            header = [name.strip().lower() for name in next(reader)]
            o, q, a = [header.index(name) for name in
                       ("question order", "question id", "self evaluation of interviewee")]
            for row in reader:
                if not row:
                    continue
                key = csv_identifier(row[o]), csv_identifier(row[q])
                if key not in allowed:
                    continue
                if key in seen:
                    raise DesignError("duplicate allow-listed assignment")
                assignment = float(row[a])
                if not np.isfinite(assignment):
                    raise DesignError("nonfinite allow-listed assignment")
                y[allowed[key]] = assignment != 0
                seen.add(key)
        if len(seen) != len(allowed):
            raise DesignError("missing allow-listed assignment")
        if np.count_nonzero(y[rows]) != 9:
            raise DesignError("expected exactly nine positive assignments per development person")
    return replace(table, y=y)


class Standardized:
    """Expose the E9 training-only preprocessing map for frozen-model application."""
    def __init__(self, raw):
        finite = np.isfinite(raw)
        observed = np.flatnonzero(finite.any(axis=0))
        selected = raw[:, observed]
        medians = np.nanmedian(np.where(np.isfinite(selected), selected, np.nan), axis=0)
        filled = np.where(np.isfinite(selected), selected, medians)
        varying = np.any(filled != filled[0], axis=0)
        self.cols = observed[varying]
        self.medians = medians[varying]
        self.training, _ = preprocess(raw, raw[:1])
        if len(self.cols):
            scaler = StandardScaler().fit(filled[:, varying])
            self.mean, self.scale = scaler.mean_, scaler.scale_

    def apply(self, raw):
        if not len(self.cols):
            return np.zeros((len(raw), 1))
        raw = raw[:, self.cols]
        return (np.where(np.isfinite(raw), raw, self.medians) - self.mean) / self.scale


def average_unseen_questions(raw, frequency):
    question = raw[:, 8:29]
    unseen = question[:, frequency > 0].sum(axis=1) == 0
    question[unseen] = frequency


def pca(training, dimension):
    n, p = training.shape
    if min(n - 1, p) < dimension:
        raise DesignError("PCA has insufficient rank")
    primal = p <= n
    gram = training.T @ training if primal else training @ training.T
    size = len(gram)
    values, vectors = eigh(gram, subset_by_index=(size - dimension, size - 1))
    values, vectors = values[::-1], vectors[:, ::-1]
    if values[-1] <= np.finfo(float).eps * max(n, p) * values[0]:
        raise DesignError("PCA has insufficient numerical rank")
    if not primal:
        vectors = (training.T @ vectors) / np.sqrt(values)
    largest = np.argmax(np.abs(vectors), axis=0)
    vectors *= np.sign(vectors[largest, np.arange(dimension)])
    return vectors / np.sqrt(values / n)


def ordered_basis(matrix, limit=None):
    """Keep columns in the stated order using blocked, twice-reorthogonalized QR."""
    depth = min(matrix.shape) if limit is None else min(limit, *matrix.shape)
    basis = np.empty((len(matrix), depth), order="F")
    keep = []
    tol = np.finfo(float).eps * max(matrix.shape) * max(1.0, math.sqrt(len(matrix)))
    for first in range(0, matrix.shape[1], 32):
        block = matrix[:, first:first + 32].copy()
        count = len(keep)
        if count:
            old = basis[:, :count]
            block -= old @ (old.T @ block)
            block -= old @ (old.T @ block)
        for j in range(block.shape[1]):
            if len(keep) == depth:
                return np.array(keep, dtype=int)
            vector = block[:, j]
            new = basis[:, count:len(keep)]
            if new.size:
                vector = vector - new @ (new.T @ vector)
            norm = np.linalg.norm(vector)
            if norm > tol:
                basis[:, len(keep)] = vector / norm
                keep.append(first + j)
    return np.array(keep, dtype=int)


@dataclass(frozen=True)
class View:
    n: np.ndarray
    duration: np.ndarray
    text: np.ndarray
    audio: np.ndarray
    t: np.ndarray
    x: np.ndarray
    z: np.ndarray
    h_base: np.ndarray
    h: np.ndarray
    b: np.ndarray


class Features:
    def __init__(self, table, train, check_dictionary=True, standard=None, partial=False):
        self.table, self.train = table, train
        raw_n, _ = nuisance(table, train, train[:1])
        self.n, self.duration, self.text, self.audio = (standard if standard is not None else
            (Standardized(raw_n), Standardized(raw_n[:, :4]),
             Standardized(table.features["T_b"][train]), Standardized(table.features["A"][train])))
        self.t_load = pca(self.text.training, 8)
        self.x_load = pca(self.audio.training, 12)
        self.used_questions = (raw_n[:, 8:29].sum(axis=0) > 0)
        self.q_frequency = raw_n[:, 8:29].mean(axis=0)
        reference = np.flatnonzero(self.used_questions)[0] + 8
        candidates = self.n.cols != reference
        self.z_columns = np.flatnonzero(candidates)[ordered_basis(self.n.training[:, candidates])]
        self.order_keep = np.any(raw_n[:, 29:] != raw_n[:1, 29:], axis=0)
        self.h_beta = None
        self.design = dict(text_pc_rank=8, audio_pc_rank=12)
        try:
            h_raw = self.h_design(raw_n)
            rank = int(np.linalg.matrix_rank(h_raw))
            self.design["h_residualization_rank"] = rank
            if rank != h_raw.shape[1]:
                raise DesignError("h residualization design has insufficient rank")
            beta = np.linalg.lstsq(h_raw, self.text.training @ self.t_load[:, 0], rcond=None)[0]
            raw_h = self.text.training @ self.t_load[:, 0] - h_raw @ beta
            self.h_sd = raw_h.std()
            if self.h_sd <= np.finfo(float).eps:
                raise DesignError("h residualization has zero residual SD")
            self.h_beta, self.raw_h = beta, raw_h / self.h_sd
            self.training = self.view_parts(raw_n, self.n.training, self.duration.training,
                                            self.text.training, self.audio.training)
            self.design.update(design_summary(table.pid[train], self.training, self.raw_h))
            if self.design["mean_rank"] != self.training.b.shape[1]:
                raise DesignError("Gaussian mean design has insufficient rank")
        except FIT_ERRORS as exc:
            if not partial:
                raise
            self.design["design_failure"] = failure_reason(exc)
            self.training = self.view_parts(raw_n, self.n.training, self.duration.training,
                                            self.text.training, self.audio.training)
        if check_dictionary:
            self.dictionary = Dictionary(self.training)

    def h_design(self, raw):
        q = raw[:, 8:29]
        order = raw[:, 29:][:, self.order_keep]
        return np.column_stack((np.ones(len(raw)), q[:, self.used_questions][:, 1:], order))

    def view_parts(self, raw, n, d, text, audio):
        t, x = text @ self.t_load, audio @ self.x_load
        h_base = h = np.full(len(t), np.nan)
        if self.h_beta is not None:
            h_base = self.h_design(raw) @ self.h_beta
            h = np.clip((t[:, 0] - h_base) / self.h_sd, -2, 2)
        z = n[:, self.z_columns]
        return View(n, d, text, audio, t, x, z, h_base, h,
                    np.column_stack((np.ones(len(t)), t, z)))

    def apply(self, rows):
        _, raw = nuisance(self.table, self.train, rows)
        average_unseen_questions(raw, self.q_frequency)
        return self.view_parts(raw, self.n.apply(raw), self.duration.apply(raw[:, :4]),
                               self.text.apply(self.table.features["T_b"][rows]),
                               self.audio.apply(self.table.features["A"][rows]))

    def swap(self, view, recipients, donors, modality, source=None):
        source = view if source is None else source
        if modality == "audio":
            return replace(view, audio=source.audio[donors], x=source.x[donors])
        t = source.t[donors]
        h = view.h if self.h_beta is None else np.clip((t[:, 0] - view.h_base) / self.h_sd, -2, 2)
        return replace(view, text=source.text[donors], t=t, h=h,
                       b=np.column_stack((np.ones(len(t)), t, view.z)))


def design_summary(pid, view, raw_h, arm="G"):
    blocks = []
    moments = []
    for rows in units(pid):
        h = view.h[rows]
        i, j = np.tril_indices(len(rows))
        blocks.append(np.column_stack((i == j, np.ones(len(i)), h[i] * h[j])))
        moments.append((h.mean(), (h ** 2).mean(), h.std(), (h ** 2).std()))
    cov = np.concatenate(blocks)
    rank = int(np.linalg.matrix_rank(cov))
    b_rank = int(np.linalg.matrix_rank(view.b))
    active = {"I": np.column_stack((np.ones(len(view.h)), view.h ** 2)),
              "Z": cov[:, :2]}.get(arm, cov)
    active_rank = int(np.linalg.matrix_rank(active))
    values = np.linalg.svd(cov, compute_uv=False)
    active_values = np.linalg.svd(active, compute_uv=False)
    quantiles = [0, .25, .5, .75, 1]
    return dict(mean_rank=b_rank, covariance_rank=rank,
                covariance_condition=float(values[0] / values[-1]) if rank == 3 else None,
                fitted_covariance_rank=active_rank, required_covariance_rank=active.shape[1],
                fitted_covariance_condition=(float(active_values[0] / active_values[-1])
                                             if active_rank == active.shape[1] else None),
                h_quantiles=np.quantile(view.h, quantiles).tolist(),
                h_squared_quantiles=np.quantile(view.h ** 2, quantiles).tolist(),
                within_person_moment_quantiles={
                    key: np.quantile(moments, quantiles, axis=0)[:, j].tolist() for j, key in
                    enumerate(("h_mean", "h_squared_mean", "h_sd", "h_squared_sd"))},
                clipped=int(np.count_nonzero(np.abs(raw_h) > 2)), h_rows=len(raw_h))


def interleave(view):
    return np.column_stack([col for j in range(12) for col in
                            ((view.t[:, j], view.x[:, j]) if j < 8 else (view.x[:, j],))])


class Dictionary:
    def __init__(self, view):
        self.count = 12 * (view.b.shape[1] + 2)
        coords = interleave(view)
        quantiles = (.5, .25, .75, *np.arange(1, 8, 2) / 8, *np.arange(1, 16, 2) / 16)
        self.knots = np.quantile(coords, quantiles, axis=0)
        raw = self.raw(view)
        self.mean = raw.mean(axis=0)
        self.scale = raw.std(axis=0)
        self.scale[self.scale == 0] = 1
        self.keep = ordered_basis((raw - self.mean) / self.scale, self.count)
        if len(self.keep) != self.count:
            raise DesignError("additive dictionary has insufficient independent columns")
        self.mean, self.scale = self.mean[self.keep], self.scale[self.keep]

    def raw(self, view):
        coords = interleave(view)
        terms = np.column_stack((coords, *(np.maximum(coords - knot, 0) for knot in self.knots[:3])))
        # Each nuisance column contributes a complete block in listed-term order.
        products = [terms * z[:, None] for z in view.z.T]
        extra = [np.maximum(coords - knot, 0) for knot in self.knots[3:]]
        return np.column_stack((terms, *products, *extra))

    def apply(self, view):
        # Apply only the ordered retained dictionary terms on evaluation rows.
        coords = interleave(view)
        n = coords.shape[1]
        raw = np.empty((len(coords), self.count))
        for out, index in enumerate(self.keep):
            block, within = divmod(int(index), 4 * n)
            if block <= view.z.shape[1]:
                hinge, coord = divmod(within, n)
                value = coords[:, coord]
                if hinge:
                    value = np.maximum(value - self.knots[hinge - 1, coord], 0)
                if block:
                    value = value * view.z[:, block - 1]
            else:
                hinge, coord = divmod(index - (1 + view.z.shape[1]) * 4 * n, n)
                value = np.maximum(coords[:, coord] - self.knots[hinge + 3, coord], 0)
            raw[:, out] = value
        return (raw - self.mean) / self.scale


class GroupStats:
    """Per-person sufficient statistics for all 12 acoustic responses."""
    def __init__(self, design, h, x, pid):
        grouped = units(pid)
        self.n = np.array([len(rows) for rows in grouped], dtype=float)
        self.weight = 1 / (len(grouped) * self.n)
        u = np.column_stack((np.ones(len(h)), h))
        self.xx = np.array([design[r].T @ design[r] for r in grouped])
        self.xu = np.array([design[r].T @ u[r] for r in grouped])
        self.uu = np.array([u[r].T @ u[r] for r in grouped])
        self.xy = np.array([design[r].T @ x[r] for r in grouped])
        self.uy = np.array([u[r].T @ x[r] for r in grouped])
        self.yy = np.array([(x[r] ** 2).sum(axis=0) for r in grouped])
        self.base = np.einsum("p,pij->ij", self.weight, self.xx)
        self.rhs = np.einsum("p,pij->ij", self.weight, self.xy)


def woodbury(uu, variances):
    sigma, intercept, slope = variances
    root = np.sqrt([intercept, slope])
    small = np.eye(2) + root * uu * root[:, None] / sigma
    gram_det = np.maximum(uu[:, 0, 0] * uu[:, 1, 1] - uu[:, 1, 0] ** 2, 0)
    det = 1 + (intercept * uu[:, 0, 0] + slope * uu[:, 1, 1]) / sigma
    det += intercept * slope * gram_det / sigma ** 2
    inverse = small[:, ::-1, ::-1].copy()
    inverse[:, 0, 1] *= -1
    inverse[:, 1, 0] *= -1
    correction = root * inverse * root[:, None] / (sigma ** 2 * det[:, None, None])
    return correction, np.log(det)


def normal_solution(gram, rhs, lam):
    penalty = np.eye(len(rhs)) * lam
    penalty[0, 0] = 0
    return solve(gram + penalty, rhs, assume_a="pos"), penalty


def group_profile(stats, coordinate, var, lam, details=False):
    sigma, intercept, slope = var
    correction, log_det = woodbury(stats.uu, var)
    weighted = correction * stats.weight[:, None, None]
    xuw = stats.xu @ weighted
    gram = stats.base / sigma - np.einsum("pik,pjk->ij", xuw, stats.xu)
    uy, xy, yy = stats.uy[:, :, coordinate], stats.xy[:, :, coordinate], stats.yy[:, coordinate]
    rhs = stats.rhs[:, coordinate] / sigma - np.einsum("pik,pk->i", xuw, uy)
    gamma, penalty = normal_solution(gram, rhs, lam)
    rr = yy - 2 * (xy @ gamma) + np.einsum("i,pij,j->p", gamma, stats.xx, gamma)
    ur = uy - np.einsum("pij,i->pj", stats.xu, gamma)
    cur = np.einsum("pij,pj->pi", correction, ur)
    quad = rr / sigma - np.einsum("pi,pi->p", ur, cur)
    objective = .5 * (stats.weight @ (stats.n * np.log(sigma) + log_det + quad)
                      + lam * (gamma[1:] @ gamma[1:]))
    if details:
        return objective, gamma, gram, penalty, quad, stats.n * np.log(sigma) + log_det
    inv_u = stats.uu / sigma - stats.uu @ correction @ stats.uu
    uir = ur / sigma - np.einsum("pij,pj->pi", stats.uu, cur)
    uir2 = uir ** 2
    trace_i = stats.n / sigma - np.einsum("pij,pji->p", correction, stats.uu)
    r_i2 = (quad - uir2 @ np.array([intercept, slope])) / sigma
    derivatives = np.column_stack((trace_i - r_i2,
                                   np.diagonal(inv_u, axis1=1, axis2=2) - uir2))
    return objective, .5 * stats.weight @ derivatives


def independent_profile(design, h, x, weight, var, lam, details=False):
    diag = var[0] + var[1] * h ** 2
    wd = weight / diag
    gram = design.T @ (wd[:, None] * design)
    gamma, penalty = normal_solution(gram, design.T @ (wd * x), lam)
    residual = x - design @ gamma
    obj = .5 * (weight @ (np.log(diag) + residual ** 2 / diag) + lam * (gamma[1:] @ gamma[1:]))
    if details:
        return obj, gamma, gram, penalty
    derivative = wd * (1 - residual ** 2 / diag)
    return obj, .5 * np.array([derivative.sum(), derivative @ (h ** 2)])


def trace_hat(gram, penalty):
    return float(np.trace(solve(gram + penalty, gram, assume_a="pos")))


def optimize_variance(profile, arm, deadline, failures=None, details=None):
    if arm == "I":
        bounds = ((1e-4, 200), (0, 100))
        starts = [((0, 1), (s + a, b)) for s, a, b in STARTS]
        starts.append(((0,), (1.1,)))
    else:
        bounds = VAR_BOUNDS
        if arm == "Z":
            starts = [((0, 1), (s, a)) for s, a, _ in STARTS] + [((0,), (1,))]
        else:
            starts = [((0, 1, 2), start) for start in STARTS]
            starts += [((0, 1), (1, .1)), ((0, 2), (1, .1))]
    free_arm = (0, 1) if arm == "Z" else tuple(range(len(bounds)))
    candidates = []
    attempts = 0

    def stationary(var, gradient, free):
        index = list(free)
        low, high = np.asarray([bounds[i] for i in index]).T
        x, grad = var[index], gradient[index]
        return (np.isfinite(grad).all()
                and np.max(np.abs(x - np.clip(x - grad, low, high))) <= TOL)

    def attempt(free, start):
        nonlocal attempts
        index = list(free)
        def objective(selected):
            check_deadline(deadline)
            var = np.zeros(len(bounds))
            var[index] = selected
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                value, gradient = profile(var)
            return value, gradient[index]

        attempts += 1
        check_deadline(deadline)
        try:
            opt = minimize(objective, start, jac=True, bounds=[bounds[i] for i in free], method="L-BFGS-B",
                           options={"gtol": TOL, "ftol": 0, "maxiter": 500})
            if not np.isfinite(opt.fun) or not np.isfinite(opt.x).all():
                return
            check_deadline(deadline)
            var = np.zeros(len(bounds))
            var[index] = opt.x
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                value, gradient = profile(var)
            if np.isfinite(value) and stationary(var, gradient, free_arm):
                candidates.append((float(value), var, attempts, list(free)))
            elif free != free_arm and np.isfinite(value) and stationary(var, gradient, free):
                attempt(free_arm, var[list(free_arm)])
        except NUMERICAL_ERRORS as exc:
            if failures is not None:
                failures.append(dict(attempt=attempts, free=list(free), reason=failure_reason(exc)))

    for free, start in starts:
        attempt(free, start)
    converged = len(candidates)
    for _, variance, attempt_number, free in sorted(candidates, key=lambda candidate: candidate[0]):
        check_deadline(deadline)
        try:
            fitted = variance if details is None else (variance, details(variance))
        except NUMERICAL_ERRORS as exc:
            converged -= 1
            if failures is not None:
                failures.append(dict(attempt=attempt_number, free=free, reason=failure_reason(exc)))
        else:
            return fitted, attempts, converged
    return None, attempts, 0


@dataclass(frozen=True)
class Gaussian:
    gamma: np.ndarray
    variance: np.ndarray
    independent: bool = False

    def marginal(self):
        v = self.variance
        return (v[:, 0], v[:, 1]) if self.independent else (v[:, 0] + v[:, 1], v[:, 2])

    def weight(self, h):
        base, slope = self.marginal()
        return self.gamma[-1] / (base + h[:, None] ** 2 * slope)

    def raw(self, view, prior, shuffled_h=None):
        mean = view.b @ self.gamma[:-1]
        w = self.weight(view.h)
        if shuffled_h is None:
            return prior + np.sum(w * (view.x - mean), axis=1)
        return prior + np.sum(w * (view.x - mean), axis=1) + np.sum(
            (self.weight(shuffled_h) - w) * view.x, axis=1)


def sham_groups(pid, qid, rng):
    people = rng.permutation(np.unique(pid))
    questions = np.unique(qid)
    if len(people) < len(questions):
        raise DesignError("sham requires at least as many fitting people as questions")
    pit = {person: j for j, person in enumerate(people)}
    shifts = dict(zip(questions, rng.choice(len(people), size=len(questions), replace=False)))
    return np.array([(pit[p] + shifts[q]) % len(people) for p, q in zip(pid, qid)])


def gaussian_family(view, raw_h, y, pid, qid, arms, deadline, seed, selected=None):
    design = np.column_stack((view.b, y - .5))
    stats = None
    weight = person_weights(pid)
    results = {}
    for arm in arms:
        penalties = (selected[arm],) if selected is not None else LAMBDAS
        report = None
        try:
            groups = sham_groups(pid, qid, np.random.default_rng(seed)) if arm == "H" else pid
            report = design_summary(groups, view, raw_h, arm)
            if report["fitted_covariance_rank"] != report["required_covariance_rank"]:
                raise DesignError("Gaussian covariance design has insufficient rank")
            if np.linalg.matrix_rank(design) != design.shape[1]:
                raise DesignError("Gaussian assignment design has insufficient rank")
            if arm == "H":
                active_stats = GroupStats(design, view.h, view.x, groups)
            elif arm != "I":
                if stats is None:
                    stats = GroupStats(design, view.h, view.x, pid)
                active_stats = stats
        except FIT_ERRORS as exc:
            for lam in penalties:
                results[arm, lam] = None, dict(attempted=0, converged=0, design_failure=failure_reason(exc),
                                               design=report)
            continue
        for lam in penalties:
            gammas, variances, dfs = [], [], []
            attempts = converged = failed = 0
            start_failures = {}
            for coordinate in range(view.x.shape[1]):
                if arm == "I":
                    def profile(var, details=False):
                        return independent_profile(design, view.h, view.x[:, coordinate], weight, var, lam, details)
                else:
                    def profile(var, details=False):
                        return group_profile(active_stats, coordinate, var, lam, details)
                def details(var):
                    _, gamma, gram, penalty, *_ = profile(var, details=True)
                    return gamma, trace_hat(gram, penalty) if selected is not None else None

                errors = []
                optimum, tried, succeeded = optimize_variance(profile, arm, deadline, errors, details)
                if errors:
                    start_failures[str(coordinate)] = errors
                attempts += tried
                converged += succeeded
                if optimum is None:
                    failed += 1
                    variances.append(None)
                    continue
                var, (gamma, df) = optimum
                gammas.append(gamma)
                variances.append(var)
                if selected is not None:
                    dfs.append(df)
            lower, upper = np.asarray(((1e-4, 200), (0, 100)) if arm == "I" else VAR_BOUNDS).T
            boundaries = [None if var is None else dict(lower=(var == lower).tolist(),
                                                        upper=(var == upper).tolist()) for var in variances]
            diagnostic = dict(attempted=attempts, converged=converged, failed_coordinates=failed, design=report,
                              boundaries_by_coordinate=boundaries, rank=design.shape[1])
            if start_failures:
                diagnostic["start_failures"] = start_failures
            diagnostic["boundary_counts"] = {
                side: np.sum([b[side] for b in boundaries if b is not None] or [[0] * len(lower)],
                             axis=0).tolist() for side in ("lower", "upper")}
            if selected is not None:
                components = 2 if arm in ("I", "Z") else 3
                diagnostic.update(parameters=12 * (design.shape[1] + components),
                                  effective_df_penalized_mean=sum(dfs) if not failed else None,
                                  effective_df=(sum(dfs) + sum(np.count_nonzero((v > lower) & (v < upper))
                                                               for v in variances) if not failed else None))
            model = None if failed else Gaussian(np.array(gammas).T, np.array(variances), arm == "I")
            results[arm, lam] = model, diagnostic
    return results


def gaussian_density(model, view, y, pid, diagonal_slope=False):
    design = np.column_stack((view.b, y - .5))
    residual = view.x - design @ model.gamma
    densities = []
    for rows in units(pid):
        h = view.h[rows]
        r = residual[rows]
        n = len(h)
        s, a, b = model.variance.T
        if diagonal_slope:
            diag = s + h[:, None] ** 2 * b
            inv = 1 / diag
            small = 1 + a * inv.sum(axis=0)
            quad = (r ** 2 * inv).sum(axis=0) - a * (r * inv).sum(axis=0) ** 2 / small
            determinant = np.log(diag).sum(axis=0) + np.log(small)
        else:
            u = np.column_stack((np.ones(n), h))
            uu = (u.T @ u)[None]
            ur = u.T @ r
            correction, det = zip(*(woodbury(uu, var) for var in model.variance))
            quad = (r ** 2).sum(axis=0) / s - np.einsum("ij,jik,kj->j", ur, np.concatenate(correction), ur)
            determinant = n * np.log(s) + np.concatenate(det)
        densities.append(float(-.5 * np.mean(n * math.log(2 * math.pi) + determinant + quad) / n))
    return np.asarray(densities)


def blocks(view, names):
    parts = {"N": view.n, "D": view.duration, "A": view.audio, "T_b": view.text}
    return np.column_stack([parts[name] for name in names])


def logistic(matrix, y, c):
    if len(np.unique(y)) < 2:
        return None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
            model = LogisticRegression(C=c, max_iter=2000, tol=1e-7).fit(matrix, y)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            return None
    return model


def linear_scores(model, matrix):
    if model is None:
        return np.full(len(matrix), np.nan)
    return matrix @ model.coef_[0] + model.intercept_[0]


def logistic_df(matrix, scores, penalty):
    p = expit(scores)
    weighted = matrix * np.sqrt(p * (1 - p))[:, None]
    # The dual trace avoids a 6,000+ square ridge normal matrix.
    gram = weighted @ weighted.T if matrix.shape[1] > len(matrix) else weighted.T @ weighted
    return trace_hat(gram, penalty * np.eye(len(gram)))


def linear_report(model, matrix, c):
    if model is None:
        return dict(attempted=1, converged=0)
    scores = linear_scores(model, matrix)
    p = expit(scores)
    weights = np.maximum(p * expit(-scores), np.finfo(float).tiny)
    centered = matrix - np.average(matrix, axis=0, weights=weights)
    weighted = centered * np.sqrt(weights)[:, None]
    gram = weighted @ weighted.T if matrix.shape[1] > len(matrix) else weighted.T @ weighted
    spectrum = np.maximum(eigh(gram, eigvals_only=True, check_finite=False), 0)
    tolerance = max(weighted.shape) * np.finfo(float).eps * spectrum[-1]
    return dict(attempted=1, converged=1,
                rank=1 + int(np.count_nonzero(spectrum > tolerance)),
                parameters=matrix.shape[1] + 1, effective_df=1 + float(np.sum(spectrum / (spectrum + 1 / c))))


def logloss(y, scores, weight):
    if not np.isfinite(scores).all():
        return np.nan
    return float(weight @ np.logaddexp(0, np.where(y == 1, -scores, scores)))


def select(grid, losses, stronger_last=False):
    if not np.isfinite(losses).all():
        return None
    order = range(len(grid) - 1, -1, -1) if stronger_last else range(len(grid))
    return grid[min(order, key=lambda j: losses[j])]


@dataclass(frozen=True)
class Flexible:
    coef: np.ndarray
    matrix: np.ndarray | None = None

    def raw(self, view, additive, offset):
        score = offset + additive[:, :len(self.coef)] @ self.coef
        if self.matrix is not None:
            score += np.einsum("ni,ij,nj->n", view.t, self.matrix, view.x)
        return score


def rank_projection(vector, additive_count):
    result = vector.copy()
    matrix = result[additive_count:].reshape(8, 12)
    u, s, vt = svd(matrix, full_matrices=False, check_finite=False)
    matrix[:] = (u[:, :4] * s[:4]) @ vt[:4]
    return result


def fit_flexible(view, dictionary, offset, y, c, bilinear, deadline):
    try:
        return optimize_flexible(view, dictionary, offset, y, c, bilinear, deadline)
    except FIT_ERRORS as exc:
        return None, dict(attempted=1, converged=0, numerical_failure=failure_reason(exc))


def optimize_flexible(view, dictionary, offset, y, c, bilinear, deadline):
    if not np.isfinite(offset).all():
        return None, dict(attempted=0, converged=0)
    add = dictionary[:, :-64] if bilinear else dictionary
    matrix = np.column_stack((add, (view.t[:, :, None] * view.x[:, None, :]).reshape(len(y), 96))
                             ) if bilinear else add
    penalty = 1 / (c * len(y))

    def objective(coef):
        check_deadline(deadline)
        logits = offset + matrix @ coef
        loss = np.logaddexp(0, np.where(y == 1, -logits, logits)).mean()
        return loss + .5 * penalty * (coef @ coef), (
            matrix.T @ (expit(logits) - y) / len(y) + penalty * coef)

    zero = np.zeros(matrix.shape[1])
    failures = []
    try:
        unconstrained = minimize(objective, zero, jac=True, method="L-BFGS-B",
                                 options={"gtol": TOL, "ftol": 0, "maxiter": 20000})
    except NUMERICAL_ERRORS as exc:
        if not bilinear:
            raise
        unconstrained = None
        failures.append(dict(start="ridge", reason=failure_reason(exc)))
    ridge_ok = bool(unconstrained is not None and np.isfinite(unconstrained.fun)
                    and np.max(np.abs(unconstrained.jac)) <= TOL)
    if not bilinear:
        return (Flexible(unconstrained.x) if ridge_ok else None), dict(attempted=1, converged=int(ridge_ok))
    if not ridge_ok and not failures:
        failures.append(dict(start="ridge", reason="unconverged"))
    candidates = []

    def projected_start(coef):
        value, grad = objective(coef)
        step = 1 / (penalty + .25)
        for _ in range(50000):
            for _ in range(60):
                proposal = rank_projection(coef - step * grad, add.shape[1])
                direction = proposal - coef
                if np.max(np.abs(direction)) <= TOL * min(step, 1):
                    candidates.append((value, coef))
                    break
                trial, new_grad = objective(proposal)
                if trial <= value - (.01 / step) * (direction @ direction):
                    break
                step *= .5
            else:
                break
            if candidates and candidates[-1][1] is coef:
                break
            change = new_grad - grad
            curvature = direction @ change
            if curvature > 0:
                step = float(np.clip((direction @ direction) / curvature, 1e-8, 1e4))
            coef, value, grad = proposal, trial, new_grad
    for name in ("zero", "truncated_ridge"):
        if name == "truncated_ridge" and not ridge_ok:
            continue
        try:
            coef = zero if name == "zero" else rank_projection(unconstrained.x, add.shape[1])
            projected_start(coef)
        except NUMERICAL_ERRORS as exc:
            failures.append(dict(start=name, reason=failure_reason(exc)))
    report = dict(attempted=1 + int(ridge_ok), converged=len(candidates), ridge_start_converged=ridge_ok)
    if failures:
        report["start_failures"] = failures
    if not candidates:
        return None, report
    _, coef = min(candidates, key=lambda candidate: candidate[0])
    return Flexible(coef[:add.shape[1]], coef[add.shape[1]:].reshape(8, 12)), report


def flexible_report(model, view, dictionary, offset, c):
    if model is None:
        return {}
    matrix = dictionary[:, :len(model.coef)]
    rank = 0
    if model.matrix is not None:
        u, s, vt = svd(model.matrix, full_matrices=True)
        rank = int(np.count_nonzero(s > s[0] * max(model.matrix.shape) * np.finfo(float).eps))
        t, x = view.t @ u, view.x @ vt.T
        tangent = (t[:, :, None] * x[:, None, :])[:, np.logical_or(
            np.arange(8)[:, None] < rank, np.arange(12)[None] < rank)]
        matrix = np.column_stack((matrix, tangent))
    return dict(rank=int(np.linalg.matrix_rank(matrix)), bilinear_rank=rank,
                parameters=len(model.coef) + (64 if model.matrix is not None else 0),
                effective_df=logistic_df(matrix, model.raw(view, dictionary, offset), 1 / c))


def calibration(score, y, pid, deadline):
    if not np.isfinite(score).all():
        return None
    weights = person_weights(pid)

    def objective(coef):
        check_deadline(deadline)
        a, k = coef
        raw = a + k * score
        residual = weights * (expit(raw) - y)
        shift = coef - [0, 1]
        return logloss(y, raw, weights) + 1e-4 * (shift @ shift), (
            np.array([residual.sum(), residual @ score]) + 2e-4 * shift)

    result = minimize(objective, [0, 1], jac=True, bounds=((None, None), (0, None)),
                      method="L-BFGS-B", options={"gtol": TOL, "ftol": 0, "maxiter": 500})
    gradient = result.jac.copy()
    if result.x[1] == 0 and gradient[1] > 0:
        gradient[1] = 0
    return result.x if np.isfinite(result.fun) and np.max(np.abs(gradient)) <= TOL else None


def deploy(raw, calibration_parameters):
    if calibration_parameters is None:
        return np.full(len(raw), np.nan)
    a, k = calibration_parameters
    return a + k * raw


class FitCache:
    """Scope transforms and supervised tuning to an exact training partition."""
    def __init__(self, table, deadline):
        self.table, self.deadline = table, deadline
        self.standard = {}
        self.transforms = {}
        self.ridges = {}
        self.ridge_failures = {}
        self.priors = {}

    def features(self, rows):
        key = tuple(rows)
        if key not in self.transforms:
            try:
                feature = Features(self.table, rows, False, self.standard.get(key), partial=True)
                self.transforms[key] = feature, feature.design
                self.standard[key] = (feature.n, feature.duration, feature.text, feature.audio)
            except FIT_ERRORS as exc:
                self.transforms[key] = None, dict(design_failure=failure_reason(exc))
        return self.transforms[key]

    def dictionary(self, feature, view, held=None):
        try:
            if not hasattr(feature, "dictionary"):
                feature.dictionary = Dictionary(view)
            return feature.dictionary.apply(view), feature.dictionary.apply(held) if held is not None else None, {}
        except FIT_ERRORS as exc:
            return None, None, dict(design_failure=failure_reason(exc))

    def ridge_views(self, train, evaluation):
        key = tuple(train)
        if key not in self.standard:
            n, _ = nuisance(self.table, train, train[:1])
            self.standard[key] = (Standardized(n), Standardized(n[:, :4]),
                                  Standardized(self.table.features["T_b"][train]),
                                  Standardized(self.table.features["A"][train]))
        _, n_test = nuisance(self.table, train, evaluation)
        average_unseen_questions(n_test, (self.table.qid[train, None] == QUESTIONS).mean(axis=0))
        matrices = (n_test, n_test[:, :4], self.table.features["T_b"][evaluation],
                    self.table.features["A"][evaluation])
        fields = ("n", "duration", "text", "audio")
        return (View(**dict(zip(fields, (s.training for s in self.standard[key]))),
                     t=None, x=None, z=None, h_base=None, h=None, b=None),
                View(**dict(zip(fields, (s.apply(x) for s, x in zip(self.standard[key], matrices)))),
                     t=None, x=None, z=None, h_base=None, h=None, b=None))

    def ridge(self, train, arm, c, view):
        check_deadline(self.deadline)
        key = (tuple(train), arm, c)
        if key not in self.ridges:
            try:
                self.ridges[key] = logistic(blocks(view, RIDGE_BLOCKS[arm]), self.table.y[train], c)
            except FIT_ERRORS as exc:
                self.ridge_failures[key] = failure_reason(exc)
                self.ridges[key] = None
        return self.ridges[key]

    def prior(self, train):
        key = tuple(train)
        if key not in self.priors:
            _, c = self.ridge_oof(train, ("N+T_b",))
            self.priors[key] = c["N+T_b"]
        c = self.priors[key]
        if c is None:
            return None
        train_view, _ = self.ridge_views(train, train[:1])
        return self.ridge(train, "N+T_b", c, train_view)

    def ridge_oof(self, train, arms):
        oof = {a: np.full((len(CS), len(train)), np.nan) for a in arms}
        losses = {a: np.zeros(len(CS)) for a in arms}
        for fit, val in inner_splits(self.table, train):
            fit_view, val_view = self.ridge_views(fit, val)
            index = np.searchsorted(train, val)
            for arm in arms:
                target = blocks(val_view, RIDGE_BLOCKS[arm])
                for j, c in enumerate(CS):
                    score = linear_scores(self.ridge(fit, arm, c, fit_view), target)
                    oof[arm][j, index] = score
                    signed = np.where(self.table.y[val] == 1, -score, score)
                    losses[arm][j] += np.logaddexp(0, signed).mean() if np.isfinite(score).all() else np.nan
        if "D" in arms:
            # Amendment A §5 lists the E10 ridge arms; D retains equal-person selection.
            y, w = self.table.y[train], person_weights(self.table.pid[train])
            losses["D"] = [logloss(y, s, w) for s in oof["D"]]
        chosen = {a: select(CS, losses[a]) for a in arms}
        if "N+T_b" in chosen:
            self.priors[tuple(train)] = chosen["N+T_b"]
        return oof, chosen

    def offsets(self, train):
        offset = np.full(len(train), np.nan)
        for fit, val in inner_splits(self.table, train):
            _, view = self.ridge_views(fit, val)
            offset[np.searchsorted(train, val)] = linear_scores(self.prior(fit), blocks(view, ("N", "T_b")))
        return offset

    def comparison_scores(self, fit, held):
        """Tune each double-withholding rival within this comparison fold's training people."""
        oof, cs = self.ridge_oof(fit, ("R", "T_b", "A"))
        fit_view, held_view = self.ridge_views(fit, held)
        raw = {}
        for arm, c in cs.items():
            model = self.ridge(fit, arm, c, fit_view) if c is not None else None
            raw[arm] = linear_scores(model, blocks(held_view, RIDGE_BLOCKS[arm]))
        raw_s = np.full(len(held), np.nan)
        if cs["T_b"] is not None and cs["A"] is not None:
            raw_s = sum(raw[a] / max(np.std(oof[a][CS.index(cs[a])]), 1e-6) for a in ("T_b", "A"))
        raw_l = np.full(len(held), np.nan)
        c = self.comparison_l_c(fit)
        if c is not None:
            feature, _ = self.features(fit)
            if feature is not None:
                view, val = feature.training, feature.apply(held)
                dictionary, held_dict, _ = self.dictionary(feature, view, val)
                if dictionary is not None:
                    model, _ = fit_flexible(view, dictionary, self.offsets(fit),
                                            self.table.y[fit], c, False, self.deadline)
                    if model is not None:
                        prior = linear_scores(self.prior(fit), blocks(val, ("N", "T_b")))
                        raw_l = model.raw(val, held_dict, prior)
        return np.column_stack((raw["R"], raw_s, raw_l))

    def comparison_l_c(self, train):
        oof = np.full((len(CS), len(train)), np.nan)
        for fit, held in inner_splits(self.table, train):
            # Release the deepest fits after this tuning split.
            cache = FitCache(self.table, self.deadline)
            feature, _ = cache.features(fit)
            if feature is None:
                continue
            view, val = feature.training, feature.apply(held)
            fit_dict, held_dict, _ = cache.dictionary(feature, view, val)
            if fit_dict is None:
                continue
            fit_offset = cache.offsets(fit)
            held_offset = linear_scores(cache.prior(fit), blocks(val, ("N", "T_b")))
            pos = np.searchsorted(train, held)
            for j, c in enumerate(CS):
                model, _ = fit_flexible(view, fit_dict, fit_offset, self.table.y[fit], c, False, self.deadline)
                if model is not None:
                    oof[j, pos] = model.raw(val, held_dict, held_offset)
        y, w = self.table.y[train], person_weights(self.table.pid[train])
        return select(CS, [logloss(y, s, w) for s in oof])


@dataclass
class Fitted:
    features: Features | None
    ridge: dict
    flexible: dict
    gaussian: dict
    prior: object
    scales: dict
    prevalence_logit: float
    additive: str | None
    diagnostics: dict
    cache: FitCache
    train: np.ndarray

    def view(self, rows):
        if self.features is not None:
            return self.features.apply(rows)
        return self.cache.ridge_views(self.train, rows)[1]

    def raw(self, view, arms):
        result = {}
        need_prior = any(a in ("L", "B", "I", "Z", "G", "H") for a in arms)
        prior = linear_scores(self.prior, blocks(view, ("N", "T_b"))) if need_prior else None
        flexible_arms = [a for a in arms if self.flexible.get(a) is not None]
        dictionary = None
        if flexible_arms:
            try:
                dictionary = self.features.dictionary.apply(view)
            except FIT_ERRORS:
                pass
        n = len(view.n)
        for arm in arms:
            if arm == "Constant":
                result[arm] = np.full(n, self.prevalence_logit)
            elif arm in RIDGE_BLOCKS:
                result[arm] = linear_scores(self.ridge[arm], blocks(view, RIDGE_BLOCKS[arm]))
            elif arm == "S":
                result[arm] = sum(linear_scores(self.ridge[a], blocks(view, RIDGE_BLOCKS[a])) / self.scales[a]
                                  for a in ("T_b", "A"))
            elif arm in flexible_arms and dictionary is not None:
                result[arm] = self.flexible[arm].raw(view, dictionary, prior)
            elif self.gaussian.get(arm) is not None:
                result[arm] = self.gaussian[arm].raw(view, prior)
            else:
                result[arm] = np.full(n, np.nan)
        return result


def fit_task(table, train, kind, deadline, seed):
    gaussian_arms = {"ordinary": ("G", "Z", "I", "H"), "double": ("G",), "permutation": ("G",)}[kind]
    ridge_arms = {"ordinary": tuple(RIDGE_BLOCKS), "double": ("N+T_b", "T_b", "A", "R"),
                  "permutation": ("N+T_b",)}[kind]
    flexible_arms = {"ordinary": ("L", "B"), "double": ("L",), "permutation": ()}[kind]
    cache = FitCache(table, deadline)
    oof, cs = cache.ridge_oof(train, ridge_arms)
    features, final_design = cache.features(train)
    target_weight = person_weights(table.pid[train])
    by_split = []
    oof_flexible = {arm: np.full((len(CS), len(train)), np.nan) for arm in flexible_arms}
    oof_gaussian = {arm: np.full((len(LAMBDAS), len(train)), np.nan) for arm in gaussian_arms}
    oof_comparison = np.full((len(train), len(ADDITIVE)), np.nan)
    for index, (fit, held) in enumerate(inner_splits(table, train)):
        position = np.searchsorted(train, held)
        if kind == "double":
            oof_comparison[position] = cache.comparison_scores(fit, held)
        feature, design = cache.features(fit)
        diagnostics = dict(design=design, flexible={}, gaussian={})
        by_split.append(diagnostics)
        if feature is None:
            continue
        view, val = feature.training, feature.apply(held)
        offset = linear_scores(cache.prior(fit), blocks(val, ("N", "T_b")))
        d_fit, d_val, dictionary_status = cache.dictionary(feature, view, val) if flexible_arms else (None, None, {})
        if dictionary_status:
            diagnostics["dictionary"] = dictionary_status
        if d_fit is not None:
            fitting_offset = cache.offsets(fit)
            for arm in flexible_arms:
                reports = []
                for j, c in enumerate(CS):
                    model, report = fit_flexible(view, d_fit, fitting_offset, table.y[fit], c,
                                                 arm == "B", deadline)
                    reports.append(report)
                    if model is not None:
                        oof_flexible[arm][j, position] = model.raw(val, d_val, offset)
                diagnostics["flexible"][arm] = reports
        if "design_failure" in design:
            continue
        models = gaussian_family(view, feature.raw_h, table.y[fit], table.pid[fit], table.qid[fit],
                                 gaussian_arms, deadline, (*seed, index))
        for arm in gaussian_arms:
            reports = []
            for j, lam in enumerate(LAMBDAS):
                model, report = models[arm, lam]
                reports.append(report)
                if model is not None:
                    oof_gaussian[arm][j, position] = model.raw(val, offset)
            diagnostics["gaussian"][arm] = reports

    y = table.y[train]
    view = features.training if features is not None else cache.ridge_views(train, train[:1])[0]
    convergence = dict(inner=by_split, final=dict(design=final_design, ridge={}, flexible={}, gaussian={}))
    ridge = {arm: cache.ridge(train, arm, c, view) if c is not None else None for arm, c in cs.items()}
    scales = {arm: max(np.std(oof[arm][CS.index(cs[arm])]), 1e-6) if cs[arm] is not None else np.nan
              for arm in ("T_b", "A") if arm in cs}
    for arm, model in ridge.items():
        try:
            report = linear_report(model, blocks(view, RIDGE_BLOCKS[arm]), cs[arm])
            error = cache.ridge_failures.get((tuple(train), arm, cs[arm]))
            if error is not None:
                report["numerical_failure"] = error
        except FIT_ERRORS as exc:
            ridge[arm] = None
            report = dict(attempted=1, converged=0, numerical_failure=failure_reason(exc))
        convergence["final"]["ridge"][arm] = report
    prior = ridge["N+T_b"]
    flex_cs, gaussian_lams, flexible, gaussian = {}, {}, {}, {}
    for arm, scores in oof_flexible.items():
        flex_cs[arm] = select(CS, [logloss(y, s, target_weight) for s in scores])
    for arm, scores in oof_gaussian.items():
        gaussian_lams[arm] = select(LAMBDAS, [logloss(y, s, target_weight) for s in scores], True)
    dictionary, _, dictionary_status = (cache.dictionary(features, view) if features is not None and flexible_arms
                                        else (None, None, {}))
    if dictionary_status:
        convergence["final"]["dictionary"] = dictionary_status
    offset = cache.offsets(train) if dictionary is not None and prior is not None else None
    for arm, c in flex_cs.items():
        model, report = None, dict(attempted=0, converged=0)
        if c is not None and offset is not None:
            model, report = fit_flexible(view, dictionary, offset, y, c, arm == "B", deadline)
            try:
                report.update(flexible_report(model, view, dictionary, offset, c))
            except FIT_ERRORS as exc:
                model = None
                report["numerical_failure"] = failure_reason(exc)
        flexible[arm], convergence["final"]["flexible"][arm] = model, report
    refit = {}
    if features is not None and "design_failure" not in final_design and prior is not None:
        refit = gaussian_family(view, features.raw_h, y, table.pid[train], table.qid[train],
                                [arm for arm in gaussian_arms if gaussian_lams[arm] is not None],
                                deadline, (*seed, 3), gaussian_lams)
    for arm, lam in gaussian_lams.items():
        gaussian[arm], convergence["final"]["gaussian"][arm] = refit.get(
            (arm, lam), (None, dict(attempted=0, converged=0)))
    chosen_additive = None
    if kind == "double":
        chosen_additive = select(ADDITIVE, [logloss(y, s, target_weight) for s in oof_comparison.T])
    convergence["selected"] = dict(ridge_c=cs, flexible_c=flex_cs, gaussian_lambda=gaussian_lams,
                                   double_rival=chosen_additive if kind == "double" else None)
    nested = [model for (rows, _, _), model in cache.ridges.items() if rows != tuple(train)]
    convergence["nested_ridge"] = dict(attempted=len(nested),
                                        converged=sum(model is not None for model in nested))
    if cache.ridge_failures:
        convergence["ridge_numerical_failures"] = {
            arm: sum(key[1] == arm for key in cache.ridge_failures) for arm in ridge_arms}
    convergence["final"]["sum"] = dict(parameters=sum(
        entry.get("parameters", 0) for arm, entry in convergence["final"]["ridge"].items()
        if arm in ("T_b", "A")), effective_df=sum(
        entry.get("effective_df", 0) for arm, entry in convergence["final"]["ridge"].items()
        if arm in ("T_b", "A"))) if all(ridge.get(a) is not None and np.isfinite(scales.get(a, np.nan))
                                        for a in ("T_b", "A")) else None
    convergence["final"]["constant"] = dict(rank=1, parameters=1, effective_df=1)
    return Fitted(features, ridge, flexible, gaussian, prior, scales,
                  float(logit(target_weight @ y)) if np.unique(y).size == 2 else np.nan,
                  chosen_additive, convergence, cache, train)


class Donors:
    """Label-blind candidate rows and fixed common uniforms for each mapping."""
    def __init__(self, pid, qid, duration, cross, seed, mappings):
        groups = units(pid)
        self.cluster = np.empty(len(pid), dtype=int)
        for group, rows in enumerate(groups):
            self.cluster[rows] = group
        low = np.minimum(duration[:, None], duration)
        high = np.maximum(duration[:, None], duration)
        duration_ok = (low > 0) & np.isfinite(high) & (high <= MAX_DURATION_RATIO * low)
        different = pid[:, None] != pid
        same_question = qid[:, None] == qid
        eligible = duration_ok & ((different & same_question) if cross else (~different & ~same_question))
        counts = eligible.sum(axis=1)
        self.rows = np.full((len(pid), max(1, int(counts.max()))), -1, dtype=int)
        self.cross = cross
        for i, row in enumerate(eligible):
            self.rows[i, :counts[i]] = np.flatnonzero(row)
        self.uniforms = np.random.default_rng(seed).random((mappings, len(pid)))

    def choose(self, weights):
        valid = self.rows >= 0
        if self.cross:
            counts = weights[:, self.cluster[self.rows]] * valid
        else:
            # A within-person donor is a different answer in the recipient's own cluster copy.
            counts = np.broadcast_to(valid, (len(weights), *valid.shape))
        cumulative = counts.cumsum(axis=-1)
        total = cumulative[:, :, -1]
        # Multiplicities affect donor weights, while copies share their recipient's uniform.
        target = self.uniforms[None] * total[:, None]
        slot = np.count_nonzero(cumulative[:, None] <= target[..., None], axis=-1)
        return np.minimum(slot, self.rows.shape[1] - 1), total > 0


def donor_sets(table, rows, fold, settings):
    return tuple(Donors(table.pid[rows], table.qid[rows], table.duration[rows], cross,
                        (CORRUPTION_SEED, fold, int(cross)), settings.mappings)
                 for cross in (False, True))


class Pairs:
    """Duration-matched opposite-assignment pairs within a person and fitted model."""
    def __init__(self, pid, y, duration):
        people = units(pid)
        self.n_people = len(people)
        self.person, self.pos, self.neg, self.starts = [], [], [], []
        for person, rows in enumerate(people):
            pos, neg = rows[y[rows] == 1], rows[y[rows] == 0]
            low = np.minimum(duration[pos, None], duration[neg])
            high = np.maximum(duration[pos, None], duration[neg])
            i, j = np.where((low > 0) & np.isfinite(high) & (high <= MAX_DURATION_RATIO * low))
            if len(i):
                self.person.append(person)
                self.starts.append(len(self.pos))
                self.pos.extend(pos[i])
                self.neg.extend(neg[j])
        self.pos, self.neg = (np.asarray(index, dtype=int) for index in (self.pos, self.neg))

    def totals(self, scores, support):
        counts = np.zeros((*support.shape[:-1], self.n_people), dtype=int)
        shape = np.broadcast_shapes(support.shape[:-1], scores.shape[:-2])
        credit = np.zeros((*shape, self.n_people, scores.shape[-1]))
        if self.starts:
            eligible = support[..., self.pos] & support[..., self.neg]
            pos, neg = scores[..., self.pos, :], scores[..., self.neg, :]
            points = np.where(np.isfinite(pos) & np.isfinite(neg), (pos > neg) + .5 * (pos == neg), np.nan)
            counts[..., self.person] = np.add.reduceat(eligible, self.starts, axis=-1)
            credit[..., self.person, :] = np.add.reduceat(
                np.where(eligible[..., None], points, 0), self.starts, axis=-2)
        return credit, counts


def ratio(numerator, denominator):
    shape = np.broadcast_shapes(np.shape(numerator), np.shape(denominator))
    return np.divide(numerator, denominator, out=np.full(shape, np.nan), where=denominator > 0)


def person_sum(values, weight):
    return np.sum(np.where(weight > 0, values, 0) * weight, axis=1)


def w_sums(pairs, score, support, multiplicities):
    credit, counts = pairs.totals(score, support)
    if credit.ndim == 4:
        credit = credit.mean(axis=1)
        counts = counts[:, 0]
    weight = multiplicities * (counts > 0)
    return person_sum(ratio(credit, counts[..., None]), weight[..., None]), weight.sum(axis=1)


def brier_orientation(candidate, full=0):
    return .005 + (candidate - full)


def simultaneous(points, boot):
    se = np.std(boot, axis=0, ddof=1)
    se[np.max(boot, axis=0) == np.min(boot, axis=0)] = 0
    estimable = np.isfinite(points) & np.isfinite(se) & (se > 0)
    critical = None
    lower = np.full(len(points), np.nan)
    if estimable.all():
        maxima = np.max((boot[:, estimable] - points[estimable]) / se[estimable], axis=1)
        critical = float(np.quantile(maxima, .95, method="inverted_cdf"))
        lower[estimable] = points[estimable] - critical * se[estimable]
    return se, lower, critical


def decision(contrasts, coverage_ok, double):
    family_defined = all(np.isfinite(values).all() and values[1] > 0 for values in contrasts.values())

    def check(name, minimum=None):
        estimate, se, lower = contrasts[name]
        if not family_defined:
            return "unevaluable"
        return "pass" if lower > 0 and (minimum is None or estimate >= minimum) else "fail"

    def combine(*items):
        return "unevaluable" if "unevaluable" in items else "fail" if "fail" in items else "pass"

    baseline = check(CONTRASTS[0], .02)
    rivals = {arm: check(f"W_G_minus_{arm}", .01) for arm in RIVALS}
    sham, shuffle = (check(f"W_G_minus_{arm}") for arm in ("H", "J"))
    if not coverage_ok:
        shuffle = "unevaluable"
    mismatch = combine(*(check(key) for key in CONTRASTS[10:22])) if coverage_ok else "unevaluable"
    density = check("density_G_minus_Z", .005)
    brier = combine(*(check(f"Brier_margin_{arm}") for arm in CONVENTIONAL))
    withheld = "unevaluable" if not np.isfinite(double) else "pass" if double > 0 else "fail"
    conditions = (baseline, combine(*rivals.values()), combine(sham, shuffle),
                  mismatch, density, brier, withheld)
    claims = dict(interaction_finding=combine(baseline, *(rivals[a] for a in RIVALS[:5]),
                                             shuffle, mismatch, withheld),
                  grouped_learning_support=combine(rivals["I"], sham, density))
    return dict(conditions={str(j): value for j, value in enumerate(conditions, 1)}, claims=claims,
                overall="promote" if all(value == "pass" for value in conditions) else "do_not_promote")


def select_view(view, rows):
    return View(*(getattr(view, name)[rows] for name in View.__dataclass_fields__))


def precompute_controls(model, view, calibrators, pools, raw, deadline):
    arms = ("G", *ADDITIVE)
    caches = {}
    for kind in (*MISMATCHES, "J"):
        pool = pools[int(kind.endswith("cross") or kind == "J")]
        recipient, slots = np.where(pool.rows >= 0)
        cache = np.full((*pool.rows.shape, 1 if kind == "J" else len(arms)), np.nan)
        caches[kind] = cache
        if model.features is None:
            continue
        for first in range(0, len(recipient), 256):
            check_deadline(deadline)
            part = slice(first, first + 256)
            r, s = recipient[part], slots[part]
            d = pool.rows[r, s]
            base = select_view(view, r)
            if kind == "J":
                full = model.gaussian["G"]
                if full is not None:
                    changed = raw["G"][r] + np.sum((full.weight(view.h[d]) - full.weight(base.h)) * base.x, axis=1)
                    cache[r, s, 0] = deploy(changed, calibrators["G"])
            else:
                altered = model.features.swap(base, r, d, kind.split("_")[0], source=view)
                changed = model.raw(altered, arms)
                cache[r, s] = np.column_stack([deploy(changed[arm], calibrators[arm]) for arm in arms])
    return caches


def speaker_neighbors(view, qid):
    results = {}
    possible = qid[:, None] != qid
    retained = possible.any(axis=1)
    for name, block in (("Baichuan", view.text), ("WavLM", view.audio)):
        dist = cdist(block, block, metric="sqeuclidean")
        dist[~possible] = np.inf
        nearest = np.argmin(dist, axis=1)
        results[name] = np.where(retained, nearest, -1)
    return results


def process_peak_bytes():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak", "working", "quota_peak", "quota_current",
                                                    "paged_peak", "paged_current", "pagefile", "page_peak")]
        count = Counters()
        count.size = ctypes.sizeof(count)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        reader = ctypes.windll.psapi.GetProcessMemoryInfo
        reader.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        if reader(kernel.GetCurrentProcess(), ctypes.byref(count), count.size):
            return count.peak
        return None
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if platform.system() == "Darwin" else peak * 1024)


def measure(start, cpu):
    return dict(elapsed_seconds=time.monotonic() - start,
                cpu_seconds=time.process_time() - cpu, process_peak_rss_bytes=process_peak_bytes())


def permuted_labels(table, index, included=None):
    rng = np.random.default_rng((CORRUPTION_SEED, 3, index))
    permuted = np.full_like(table.y, -1)
    for rows in units(table.pid):
        sources = rng.permutation(rows)
        if included is None or included[rows[0]]:
            permuted[rows] = table.y[sources]
    return replace(table, y=permuted)


def evaluate_task(table, task, settings, deadline):
    """Fit, calibrate and deploy without evaluating any outer-test endpoint."""
    kind, fold, index = task
    start, cpu = time.monotonic(), time.process_time()
    qgroup = index if kind == "double" else None
    train, cal, test = partitions(table, fold, qgroup)
    if kind == "permutation":
        table = permuted_labels(table, index, table.fold != fold)
    result = {}
    try:
        model = fit_task(table, train, kind, deadline, (FIT_SEED, fold, index + 1))
        result["diagnostics"] = model.diagnostics
    except FIT_ERRORS as exc:
        return dict(design_failure=failure_reason(exc), timing=measure(start, cpu))
    arms = ARMS if kind == "ordinary" else ("G",)
    if kind == "double" and model.additive:
        arms = (*arms, model.additive)
    cal_view = model.view(cal)
    cal_raw = model.raw(cal_view, arms)
    calibrators = {}
    model.diagnostics["calibration"] = {}
    for arm, score in cal_raw.items():
        failure = {}
        try:
            params = calibration(score, table.y[cal], table.pid[cal], deadline)
        except FIT_ERRORS as exc:
            params = None
            failure["numerical_failure"] = failure_reason(exc)
        calibrators[arm] = params
        model.diagnostics["calibration"][arm] = dict(
            converged=params is not None, zero_slope=bool(params is not None and params[1] == 0), **failure)
    view = model.view(test)
    raw = model.raw(view, arms)
    deployed = np.column_stack([deploy(raw[arm], calibrators[arm]) for arm in arms])
    for i, arm in enumerate(arms):
        if not np.isfinite(deployed[:, i]).all():
            deployed[:, i] = np.nan
            calibrators[arm] = None  # Unusable deployment also invalidates corruptions.
    if kind == "ordinary":
        pools = donor_sets(table, test, fold, settings)
        result.update(deployed=deployed,
                      controls=precompute_controls(model, view, calibrators, pools, raw, deadline),
                      speaker_neighbors=speaker_neighbors(view, table.qid[test]),
                      density_inputs=(view.b, view.h, view.x, model.gaussian["G"], model.gaussian["Z"])
                      if model.features is not None else None)
    else:
        if kind == "double" and model.additive is None:
            deployed = np.column_stack((deployed, np.full(len(test), np.nan)))
        result.update(deployed=deployed, comparison=model.additive if kind == "double" else None)
    result["timing"] = measure(start, cpu)
    result["arm_status"] = fit_arm_status(result, kind)
    return result


def task_scores(record, arms, rows):
    score = record.get("deployed")
    if not isinstance(score, np.ndarray) or score.shape != (rows, len(arms)) or "design_failure" in record:
        return np.full((rows, len(arms)), np.nan)
    calibration = record.get("diagnostics", {}).get("calibration", {})
    status = record.get("arm_status")
    valid = [status[arm]["deployed"] if status is not None and arm in status else
             calibration.get(arm, {}).get("converged", False) for arm in arms]
    return np.where(np.asarray(valid) & np.isfinite(score).all(axis=0), score, np.nan)


def test_density(record, y, pid):
    density = np.full((len(units(pid)), 2), np.nan)
    if record.get("density_inputs") is not None:
        b, h, x, g, z = record["density_inputs"]
        view = View(None, None, None, None, None, x, None, None, h, b)
        if g is not None:
            g_density = gaussian_density(g, view, y, pid)
            density[:, 1] = g_density - gaussian_density(g, view, y, pid, True)
            if z is not None:
                density[:, 0] = g_density - gaussian_density(z, view, y, pid)
    return density


class FoldEvaluation:
    def __init__(self, table, fold, result, settings, synthetic=False):
        _, _, rows = partitions(table, fold)
        self.pid = table.pid[rows]
        self.y = synthetic_assignments(self.pid) if synthetic else table.y[rows]
        self.people = units(self.pid)
        self.pairs = Pairs(self.pid, self.y, table.duration[rows])
        self.pools = donor_sets(table, rows, fold, settings)
        self.arms = ("G", *ADDITIVE)
        self.cols = [ARMS.index(arm) for arm in self.arms]
        self.score = task_scores(result, ARMS, len(rows))
        self.valid = np.isfinite(self.score).all(axis=0)
        self.controls = result.get("controls", {})
        self.control_valid = {}
        for kind, cache in self.controls.items():
            pool = self.pools[int(kind.endswith("cross") or kind == "J")]
            self.control_valid[kind] = np.isfinite(cache[pool.rows >= 0]).all(axis=0)
        brier = (expit(self.score) - self.y[:, None]) ** 2
        self.brier = np.array([brier[r].mean(axis=0) for r in self.people])
        differences = brier[:, :len(CONVENTIONAL)] - brier[:, ARMS.index("G"), None]
        self.density = test_density(result, self.y, self.pid)
        fixed = np.column_stack((self.density, [stable_sum(differences[r].T) / len(r) for r in self.people]))
        self.fixed_point = stable_sum(fixed.T)
        self.fixed_centered = fixed - fixed[:1]

    def contributions(self, weights):
        b, nrows = len(weights), len(self.pid)
        all_rows = np.ones((b, nrows), dtype=bool)
        full, count = self.pairs.totals(self.score[None], all_rows)
        full[..., ~self.valid] = np.nan
        g = full[..., ARMS.index("G")]
        paired = np.stack((g - .5 * count, *(g - full[..., ARMS.index(a)] for a in (*RIVALS, "H"))), axis=-1)
        brier = person_sum(self.brier[None], weights[..., None])
        deviation = (weights[..., None] - 1) * self.fixed_centered
        slots_within, within = self.pools[0].choose(weights)
        slots_cross, cross = self.pools[1].choose(weights)
        support = within & cross
        intact, overlap = self.pairs.totals(self.score[:, self.cols][None], support)
        intact[..., ~self.valid[self.cols]] = np.nan
        overlap_weight = weights * (overlap > 0)
        j_base = ratio(intact[..., :1], overlap[..., None])
        intact_gap = intact[..., :1] - intact[..., 1:]
        mismatch = []
        for kind in (*MISMATCHES, "J"):
            is_cross = kind.endswith("cross") or kind == "J"
            slots = slots_cross if is_cross else slots_within
            cache = self.controls.get(kind)
            widths = 1 if kind == "J" else len(self.arms)
            if cache is None:
                alt = np.full((b, len(self.people), widths), np.nan)
            else:
                scores = cache[np.arange(nrows), slots]
                alt, _ = self.pairs.totals(scores, support[:, None])
                alt = alt.sum(axis=1)
                valid = self.control_valid[kind] & self.valid[self.cols[:widths]]
                alt[..., ~valid] = np.nan
            mappings = slots.shape[1]
            if kind == "J":
                j = ratio(alt, (overlap * mappings)[..., None])
                j_gap = ratio(intact[..., :1] * mappings - alt, (overlap * mappings)[..., None])
            else:
                mismatch.append(intact_gap * mappings - (alt[..., :1] - alt[..., 1:]))
        mismatch = ratio(np.stack(mismatch, axis=-1).reshape(b, len(self.people), -1),
                         (overlap * mappings)[..., None])
        full_values = ratio(np.concatenate((full, paired), axis=-1), count[..., None])
        controls = np.concatenate((j, j_base, j_gap, mismatch), axis=-1)
        valid = np.r_[self.valid, self.valid[ARMS.index("G")] &
                      self.valid[[ARMS.index(a) for a in ("G", *RIVALS, "H")]]]
        intact_valid = self.valid[self.cols]
        j_valid = intact_valid[0] & self.control_valid.get("J", np.zeros(1, bool))[0]
        mismatch_valid = np.stack([self.control_valid.get(k, np.zeros(len(self.arms), bool)) &
                                   intact_valid for k in MISMATCHES], axis=1)
        control_valid = np.r_[j_valid, intact_valid[0], j_valid,
                              (mismatch_valid[:1] & mismatch_valid[1:]).ravel()]
        return (full_values, weights * (count > 0), valid), (controls, overlap_weight, control_valid), brier, deviation


def stable_sum(values):
    return np.array([math.fsum(row) for row in values.reshape(-1, values.shape[-1])]).reshape(values.shape[:-1])


def centered_w(contributions):
    values, weights, valid = zip(*contributions)
    values = np.concatenate(values, axis=1)
    weights = np.concatenate(weights, axis=1)
    reference = values[np.arange(len(weights)), np.argmax(weights > 0, axis=1)]
    centered = values - reference[:, None, :]
    exact = np.array([[math.fsum(np.repeat(column, draw.astype(np.int64))) for column in row.T]
                      for row, draw in zip(centered, weights)])
    mean = reference + ratio(exact, weights.sum(axis=1)[:, None])
    mean[:, ~np.all(valid, axis=0)] = np.nan
    return mean


def bootstrap_weights(folds, start, size, point=False):
    for fold, evaluation in enumerate(folds):
        count = len(evaluation.people)
        if point:
            yield np.ones((1, count), dtype=int)
            continue
        # Independent numbered draws permit exact resume and parallel batches.
        yield np.array([np.bincount(np.random.default_rng((BOOT_SEED, j, fold)).integers(count, size=count),
                                   minlength=count) for j in range(start, start + size)])


def evaluation_batch(folds, start, size, deadline, point=False):
    check_deadline(deadline)
    full, controls, brier, deviations = zip(*(fold.contributions(w) for fold, w in
                                             zip(folds, bootstrap_weights(folds, start, size, point))))
    people = sum(len(fold.people) for fold in folds)
    fixed_point = stable_sum(np.stack([fold.fixed_point for fold in folds], axis=-1)) / people
    # Each fold's multiplicities sum to its original size, so its reference cancels.
    fixed = fixed_point if point else fixed_point + stable_sum(
        np.concatenate(deviations, axis=1).transpose(0, 2, 1)) / people
    fixed = np.broadcast_to(fixed, (len(brier[0]), len(fixed_point)))
    density, brier_differences = fixed[:, :2], fixed[:, 2:]
    brier = np.sum(brier, axis=0) / people
    n = len(ARMS)
    full = centered_w(full)
    control = centered_w(controls)
    w, paired = full[:, :n], full[:, n:]
    j, j_base = control[:, 0], control[:, 1]
    density_valid = all(fold.valid[[ARMS.index("G"), ARMS.index("Z")]].all() for fold in folds)
    density_gate = density[:, 0] if density_valid else np.full(len(w), np.nan)
    family = np.column_stack((paired, control[:, 2:], density_gate, brier_orientation(brier_differences)))
    return family, w, brier, np.column_stack((density_gate, density[:, 1])), j, j_base


def double_withheld(table, tasks):
    per_fold, credit_total, count_total, exact_terms = [], [], [], []
    valid = np.ones(2, dtype=bool)
    for fold in FOLDS:
        people = np.unique(table.pid[table.fold == fold])
        sums = np.zeros((len(people), 2))
        counts = np.zeros(len(people), dtype=int)
        for group in range(3):
            _, _, rows = partitions(table, fold, group)
            record = tasks.get(("double", fold, group), {})
            rival = record.get("comparison")
            score = task_scores(record, ("G", rival), len(rows))
            valid &= np.isfinite(score).all(axis=0)
            valid[1] &= rival in ADDITIVE
            credit, count = Pairs(table.pid[rows], table.y[rows], table.duration[rows]).totals(
                score, np.ones(len(rows), dtype=bool))
            local = np.searchsorted(people, np.unique(table.pid[rows]))
            sums[local] += credit
            counts[local] += count
        values = ratio(sums, counts[:, None])
        eligible = counts > 0
        per_fold.append(dict(people_with_pairs=int(eligible.sum()), pairs=int(counts.sum())))
        credit_total.append(values[eligible])
        count_total.append(int(eligible.sum()))
        exact_terms.extend(zip(sums[eligible, 0], sums[eligible, 1], counts[eligible]))
    denominator = sum(count_total)
    result = np.concatenate(credit_total).sum(axis=0) / denominator if denominator else np.full(2, np.nan)
    result[~valid] = np.nan
    if not denominator or not valid.all() or not np.isfinite(result).all():
        return np.nan, result, per_fold
    # Credits are half-integers: the signed gain is computed exactly, then converted once.
    gain = sum((Fraction(int(2 * (g - a)), 2 * int(n)) for g, a, n in exact_terms), Fraction(0)) / denominator
    return float(gain), result, per_fold


def coverage_summary(table, settings):
    diagnostics = []
    for fold in FOLDS:
        _, _, rows = partitions(table, fold)
        within, cross = (np.any(pool.rows >= 0, axis=1)
                         for pool in donor_sets(table, rows, fold, settings))
        common = int(np.count_nonzero(within & cross))
        diagnostics.append(dict(fold=fold, answers=len(rows), within=int(within.sum()),
                                cross=int(cross.sum()), common=common, fraction=common / len(rows),
                                passes=10 * common >= 7 * len(rows)))
    return diagnostics


def coverage_passes(coverage):
    if (len(coverage) != len(FOLDS)
            or any(not isinstance(c, dict) or type(c.get("fold")) is not int for c in coverage)
            or {c.get("fold") for c in coverage} != set(FOLDS)):
        return False
    for cell in coverage:
        n, common, within, cross = (cell.get(key) for key in ("answers", "common", "within", "cross"))
        if (any(type(value) is not int for value in (n, common, within, cross))
                or not 0 <= common <= min(within, cross) <= max(within, cross) <= n
                or n <= 0 or common < within + cross - n or 10 * common < 7 * n):
            return False
    return True


def preflight(table):
    details = []
    for kind, fold, group in tasks_for("ordinary", "double"):
        train, cal, test = partitions(table, fold, group if kind == "double" else None)
        partitions_to_check = [train, *(fit for fit, _ in inner_splits(table, train))]
        reports = []
        for index, fit in enumerate(partitions_to_check):
            try:
                feature = Features(table, fit)
                report = dict(feature.design, dictionary_rank=feature.dictionary.count)
                if kind == "ordinary":
                    seed = (FIT_SEED, fold, 0, index - 1 if index else 3)
                    sham = sham_groups(table.pid[fit], table.qid[fit], np.random.default_rng(seed))
                    report["sham"] = design_summary(sham, feature.training, feature.raw_h, "H")
                if any(d["fitted_covariance_rank"] != d["required_covariance_rank"]
                       for d in (report, report.get("sham", report))):
                    report["design_failure"] = "Gaussian covariance design has insufficient rank"
                reports.append(report)
            except (DesignError, np.linalg.LinAlgError) as exc:
                reports.append(dict(design_failure=str(exc) if isinstance(exc, DesignError)
                                    else "linear algebra failed"))
        details.append(dict(task=kind, fold=fold, question_group=group if kind == "double" else None,
                            people=[len(np.unique(table.pid[r])) for r in (train, cal, test)],
                            ordinary_and_inner_designs=reports))
    coverage = coverage_summary(table, Settings())
    return dict(rows=len(table.pid), people=len(np.unique(table.pid)), coverage=coverage, designs=details,
                design_checks_pass=all("design_failure" not in item for record in details
                                       for item in record["ordinary_and_inner_designs"]),
                common_support_pass=coverage_passes(coverage))


def tasks_for(*kinds, permutations=0):
    for kind in kinds:
        if kind == "ordinary":
            yield from ((kind, fold, -1) for fold in FOLDS)
        elif kind == "double":
            yield from ((kind, fold, group) for fold in FOLDS for group in range(3))
        else:
            yield from ((kind, fold, j) for j in range(permutations) for fold in FOLDS)


def num(value):
    return float(value) if np.isfinite(value) else None


def numbered_aggregate(table, tasks, count):
    estimates = []
    for index in range(count):
        total, people = 0.0, 0
        pseudo = permuted_labels(table, index)
        for fold in FOLDS:
            _, _, rows = partitions(table, fold)
            p = Pairs(pseudo.pid[rows], pseudo.y[rows], pseudo.duration[rows])
            score = task_scores(tasks["permutation", fold, index], ("G",), len(rows))
            if not np.isfinite(score).all():
                total = np.nan
            value, n = w_sums(p, score[None], np.ones((1, len(rows)), bool),
                              np.ones((1, p.n_people), int))
            total += value[0, 0]
            people += n[0]
        estimates.append(total / people if people else np.nan)
    return np.array(estimates)


def task_reports(tasks, include_permutations=False):
    return [dict(task=kind, fold=fold, question_group=index if kind == "double" else None,
                 **({"permutation_index": index} if kind == "permutation" else {}),
                 **{k: record[k] for k in ("diagnostics", "design_failure", "timing") if k in record})
            for (kind, fold, index), record in tasks.items() if kind != "permutation" or include_permutations]


def speaker_counts(neighbors, pid):
    for name, nearest in neighbors.items():
        valid = nearest >= 0
        yield name, (int(np.count_nonzero(valid & (pid == pid[nearest]))), int(valid.sum()))


def aggregate(table, tasks, coverage, point, boot, permutations, manifest, qualification, elapsed):
    points, w, brier, density, j, j_base = (x[0] for x in point)
    se, lower, critical = simultaneous(points, boot)
    indexed = dict(zip(CONTRASTS, zip(points, se, lower)))
    double, double_arms, double_counts = double_withheld(table, tasks)
    conditions = decision(indexed, coverage_passes(coverage), double)
    speakers = {}
    for task, record in tasks.items():
        if task[0] != "ordinary" or "speaker_neighbors" not in record:
            continue
        _, _, rows = partitions(table, task[1])
        for name, (correct, total) in speaker_counts(record["speaker_neighbors"], table.pid[rows]):
            a, b = speakers.get(name, (0, 0))
            speakers[name] = a + correct, b + total
    permuted = numbered_aggregate(table, tasks, permutations)
    finite = permuted[np.isfinite(permuted)]
    perm_report = dict(requested=permutations, evaluable=len(finite))
    if len(finite):
        perm_report.update(mean_W=float(finite.mean()), min_W=float(finite.min()), max_W=float(finite.max()))
        if np.isfinite(w[ARMS.index("G")]) and len(finite) == permutations:
            perm_report["upper_tail_fraction_plus_one"] = float(
                (1 + np.count_nonzero(finite >= w[ARMS.index("G")])) / (1 + permutations))
    perm_convergence = [convergence_summary(record) for key, record in tasks.items() if key[0] == "permutation"]
    perm_report["design_failures"] = sum("design_failure" in report for report in perm_convergence)
    for field in ("attempted", "converged", "failed_coordinates", "calibration_attempted",
                  "calibration_converged"):
        perm_report[field] = sum(report.get(field, 0) for report in perm_convergence)
    timing = [record["timing"] for record in tasks.values()]
    return dict(manifest=manifest, arms={a: dict(W=num(w[i]), brier=num(brier[i])) for i, a in enumerate(ARMS)},
                contrasts={key: dict(estimate=num(v[0]), se=num(v[1]), lower=num(v[2]))
                           for key, v in indexed.items()},
                critical_value=critical, **conditions, coverage=coverage,
                double_withholding=dict(estimate=num(double), W_G=num(double_arms[0]),
                                        W_selected_additive=num(double_arms[1]), coverage=double_counts),
                density=dict(estimate=num(density[0]), correlated_minus_diagonal_slope=num(density[1])),
                shuffle=dict(W_J=num(j), W_G_on_J_support=num(j_base)),
                speaker_probe={name: dict(correct=a, queries=b, accuracy=a / b if b else None)
                               for name, (a, b) in speakers.items()},
                label_shuffle=perm_report, mismatch_refit="not_run_optional",
                fits=task_reports(tasks), timing=dict(qualification=qualification, elapsed_seconds=elapsed,
                                          fit_worker_cpu_seconds=sum(t["cpu_seconds"] for t in timing),
                                          largest_fit_worker_peak_rss_bytes=max(
                                              (t["process_peak_rss_bytes"] or 0 for t in timing), default=0)))


def atomic_file(path, writer):
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".e11-tmp-")
    os.close(fd)
    try:
        writer(temporary)
        os.link(temporary, path)  # atomic publication, including the no-overwrite guarantee
    finally:
        os.unlink(temporary)


def save_json(path, payload):
    encoded = json.dumps(payload, allow_nan=False, indent=2) + "\n"
    atomic_file(path, lambda name: Path(name).write_text(encoded, encoding="utf-8"))


def save_checkpoint(path, payload):
    atomic_file(path, lambda name: joblib.dump(payload, name))


@contextmanager
def directory_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".e11.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError("the output directory is already in use") from None
        else:
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise RuntimeError("the output directory is already in use") from None
        if any(output.glob(".e11-tmp-*")):
            raise RuntimeError("orphan E11 temporary artifact")
        yield


def input_signature(table, manifest, settings):
    digest = hashlib.sha256()
    for array in (table.pid, table.order, table.qid, table.y, table.fold, table.duration, table.chars,
                  table.features["T_b"], table.features["A"]):
        array = np.ascontiguousarray(array)
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(memoryview(array).cast("B"))
    context = {key: manifest.get(key) for key in ("protocol_sha256", "amendment_sha256", "code_sha256", "seeds",
                                                  "table_sha256", "split_sha256", "versions")}
    digest.update(json.dumps(dict(manifest=context, settings=vars(settings)), sort_keys=True).encode())
    return digest.hexdigest()


def experiment_start(output, started, jobs):
    path = output / ".e11-start.joblib"
    if path.exists():
        record = joblib.load(path)
        verify_payload_digest(record)
        signature = record.get("signature")
        verify_metadata(record, signature, "start", "run", {})
        if (not is_signature(signature) or not finite_number(record.get("started"))
                or record["started"] <= 0 or record["started"] > time.time() or record.get("jobs") != jobs):
            raise RuntimeError("invalid experiment start or worker count changed")
        return record
    if (output / ".e11-context.joblib").exists() or experiment_artifacts(output):
        raise RuntimeError("orphan E11 artifacts without an experiment start")
    record = dict(artifact_metadata(os.urandom(32).hex(), "start", "run", {}), started=started, jobs=jobs)
    save_checkpoint(path, with_payload_digest(record))
    return record


def checkpoint_context(output, table, manifest, settings, start):
    path = output / ".e11-context.joblib"
    inputs = input_signature(table, manifest, settings)
    dimensions = dict(rows=len(table.pid), draws=settings.draws, mappings=settings.mappings)
    if path.exists():
        previous = joblib.load(path)
        verify_payload_digest(previous)
        verify_metadata(previous, start["signature"], "context", "run", dimensions)
        if (previous["inputs"] != inputs or previous["jobs"] != start["jobs"]
                or previous["started"] != start["started"]):
            raise RuntimeError("checkpoint inputs, code, environment, settings or worker count changed")
        return previous
    if experiment_artifacts(output):
        raise RuntimeError("orphan E11 artifacts without a run context")
    current = dict(artifact_metadata(start["signature"], "context", "run", dimensions),
                   inputs=inputs, started=start["started"], jobs=start["jobs"])
    save_checkpoint(path, with_payload_digest(current))
    return current


def experiment_artifacts(output):
    return set(output.glob("fit_*.joblib")) | set(output.glob("bootstrap_*.joblib")) | {
        output / name for name in ("qualification_E11.json", "fit_diagnostics_E11.json", "results_E11.json")
        if (output / name).exists()}


def is_signature(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def artifact_metadata(signature, kind, task, dimensions):
    return dict(signature=signature, artifact_type=kind, task=task, dimensions=dimensions)


def verify_metadata(record, signature, kind, task, dimensions):
    expected = artifact_metadata(signature, kind, task, dimensions)
    if not isinstance(record, dict) or any(record.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"{kind} artifact does not match this run or task")


def with_payload_digest(record):
    return dict(record, payload_digest=joblib.hash(record, hash_name="sha1"))


def verify_payload_digest(record):
    if not isinstance(record, dict) or record.get("payload_digest") != joblib.hash(
            {key: value for key, value in record.items() if key != "payload_digest"}, hash_name="sha1"):
        raise RuntimeError("checkpoint payload digest mismatch")


def fit_dimensions(table, task, settings):
    kind, fold, index = task
    train, cal, test = partitions(table, fold, index if kind == "double" else None)
    dimensions = dict(fitting_rows=len(train), calibration_rows=len(cal), outer_rows=len(test),
                      columns={"ordinary": len(ARMS), "double": 2, "permutation": 1}[kind])
    if kind == "ordinary":
        within, cross = donor_sets(table, test, fold, settings)
        dimensions["control_shapes"] = {
            name: [len(test), (cross if name.endswith("cross") or name == "J" else within).rows.shape[1],
                   1 if name == "J" else 1 + len(ADDITIVE)]
            for name in (*MISMATCHES, "J")}
    return dimensions


def fit_arm_status(result, kind):
    diagnostics = result["diagnostics"]
    selected, final, inner = (diagnostics[key] for key in ("selected", "final", "inner"))
    rival = selected["double_rival"]
    if ((kind == "double" and rival not in (None, *ADDITIVE))
            or (kind != "double" and rival is not None)
            or (kind != "ordinary" and result.get("comparison") != rival)):
        raise RuntimeError("fit artifact comparison does not match selected double rival")
    arms = ARMS if kind == "ordinary" else (("G", rival) if kind == "double" else ("G",))
    calibration = diagnostics["calibration"]
    if len(inner) != 3 or calibration.keys() != {arm for arm in arms if arm is not None}:
        raise RuntimeError("fit artifact has incomplete inner or calibration diagnostics")

    def converged(report):
        return (report.get("converged", 0) > 0 and not report.get("failed_coordinates", 0)
                and not ({"design_failure", "numerical_failure"} & report.keys()))

    def covariance_ok(arm, report):
        design = report.get("design") or {}
        rank = 2 if arm in ("I", "Z") else 3
        return design.get("required_covariance_rank") == design.get("fitted_covariance_rank") == rank

    ridge = {arm: (c in CS, c in CS and converged(final["ridge"][arm]))
             for arm, c in selected["ridge_c"].items()}
    prior_fit = ridge["N+T_b"][1]
    status = {}
    for arm, column in zip(arms, result["deployed"].T):
        if arm is None:
            if not np.isnan(column).all():
                raise RuntimeError("fit artifact has scores without a selected double rival")
            continue
        design = True
        if arm == "Constant":
            tuned, fitted = True, final["constant"].get("rank") == 1
        elif arm in RIDGE_BLOCKS:
            tuned, fitted = ridge[arm]
        elif arm == "S":
            tuned, fitted = (all(values) for values in zip(ridge["T_b"], ridge["A"]))
        else:
            flexible = arm in ("L", "B")
            section, key, grid = ("flexible", "flexible_c", CS) if flexible else (
                "gaussian", "gaussian_lambda", LAMBDAS)
            parameter = selected[key][arm]
            fitted_report = final[section][arm]
            inner_reports = [split[section].get(arm, []) for split in inner]
            candidate_reports = ([reports[grid.index(parameter)] for reports in inner_reports]
                                 if parameter in grid and all(len(r) == len(grid) for r in inner_reports) else [])
            tuned = bool(candidate_reports) and all(converged(report) for report in candidate_reports)
            designs = [split["design"] for split in (*inner, final)]
            design = all(d.get("text_pc_rank") == 8 and d.get("audio_pc_rank") == 12 for d in designs)
            if flexible:
                design &= all("dictionary" not in split for split in (*inner, final))
            else:
                design &= (all("design_failure" not in d for d in designs)
                           and all(covariance_ok(arm, r) for r in (*candidate_reports, fitted_report)))
            fitted = design and tuned and prior_fit and converged(fitted_report)
        calibrated = calibration[arm]["converged"]
        deployed = bool(np.isfinite(column).all())
        if (type(calibrated) is not bool or (calibrated and not fitted)
                or (calibration[arm].get("zero_slope") and not calibrated)
                or (deployed and not calibrated) or (not deployed and not np.isnan(column).all())):
            raise RuntimeError(f"fit artifact has inconsistent {arm} fit, calibration or deployed scores")
        status[arm] = dict(design=bool(design), tuned=bool(tuned), fit=bool(fitted),
                           calibrated=calibrated, deployed=deployed)
    return status


def verify_fit(result, task, dimensions):
    if "design_failure" in result:
        if set(result) != {"design_failure", "timing"}:
            raise RuntimeError("failed fit artifact contains unexpected fields")
    else:
        rows = dimensions["outer_rows"]
        if np.shape(result.get("deployed")) != (rows, dimensions["columns"]):
            raise RuntimeError("fit artifact has invalid deployed dimensions")
        status = fit_arm_status(result, task[0])
        if result.get("arm_status") != status:
            raise RuntimeError("fit artifact arm status does not match its diagnostics and deployed columns")
        if task[0] == "ordinary":
            control = result.get("controls", {})
            neighbors = result.get("speaker_neighbors", {})
            if (control.keys() != dimensions["control_shapes"].keys()
                    or any(list(np.shape(control[name])) != shape
                           for name, shape in dimensions["control_shapes"].items())
                    or neighbors.keys() != {"Baichuan", "WavLM"}
                    or any(np.shape(v) != (rows,) or not np.all((v >= -1) & (v < rows))
                           for v in neighbors.values())):
                raise RuntimeError("fit artifact has invalid control or speaker dimensions")
            density = result.get("density_inputs")
            fitted = [status[arm]["fit"] for arm in ("G", "Z")]
            if density is None:
                if any(fitted):
                    raise RuntimeError("fit artifact lacks required density inputs")
            else:
                b, h, x, *models = density
                if (len(models) != 2 or np.ndim(b) != 2 or b.shape[0] != rows
                        or np.shape(h) != (rows,) or np.shape(x) != (rows, 12)
                        or any((m is not None) != ok or (ok and (
                            np.shape(m.gamma) != (b.shape[1] + 1, 12) or np.shape(m.variance) != (12, 3)
                            or not np.isfinite(m.gamma).all() or not np.isfinite(m.variance).all()))
                               for m, ok in zip(models, fitted))):
                    raise RuntimeError("fit artifact has invalid density inputs")
            for kind, values in control.items():
                arms = ("G",) if kind == "J" else ("G", *ADDITIVE)
                if any(not status[arm]["deployed"] and not np.isnan(values[..., i]).all()
                       for i, arm in enumerate(arms)):
                    raise RuntimeError("fit artifact has control scores for an undeployed arm")
    verify_timing(result["timing"])


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


TIMING_FIELDS = {"elapsed_seconds", "cpu_seconds", "process_peak_rss_bytes"}


def verify_timing(record):
    if (set(record) != TIMING_FIELDS
            or any(not finite_number(record[k]) or record[k] < 0
                   for k in ("elapsed_seconds", "cpu_seconds"))
            or (record["process_peak_rss_bytes"] is not None
                and (type(record["process_peak_rss_bytes"]) is not int or record["process_peak_rss_bytes"] < 0))):
        raise RuntimeError("artifact has invalid timing fields")


def workers(jobs, output, calls, deadline):
    if jobs == 1:
        for function, args in calls:
            yield function(*args)
        return
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        with joblib.Parallel(n_jobs=jobs, return_as="generator_unordered", temp_folder=str(output),
                             pre_dispatch="n_jobs", batch_size=1) as pool:
            yield from pool(joblib.delayed(limited)(function, args, deadline) for function, args in calls)


def limited(function, args, deadline):
    with threadpool_limits(limits=1), watch_deadline(deadline):
        return function(*args)


def tagged(function, key, *args):
    return key, function(*args)


def convergence_summary(result):
    if "design_failure" in result:
        return dict(design_failure=result["design_failure"])
    counts = dict(attempted=0, converged=0, failed_coordinates=0,
                  calibration_attempted=0, calibration_converged=0)

    def visit(item):
        if isinstance(item, dict):
            if "attempted" in item:
                counts["attempted"] += item["attempted"]
                counts["converged"] += item["converged"]
                counts["failed_coordinates"] += item.get("failed_coordinates", 0)
            for part in item.values():
                visit(part)
        elif isinstance(item, list):
            for part in item:
                visit(part)

    reports = result["diagnostics"]
    visit(reports)
    counts["calibration_attempted"] = len(reports["calibration"])
    counts["calibration_converged"] = sum(r["converged"] for r in reports["calibration"].values())
    return counts


def projected_time(benchmarks, jobs, pending):
    return sum(math.ceil(n / jobs) * benchmarks[stage]["elapsed_seconds"]
               for stage, n in pending.items())


BENCHMARK_TASKS = (("ordinary", 0, -1), ("double", 0, 0), ("permutation", 0, 0))
CONVERGENCE_COUNTS = {"attempted", "converged", "failed_coordinates",
                      "calibration_attempted", "calibration_converged"}
PROJECTION_TOL_SECONDS = 1e-8


def qualification_projection(benchmarks, jobs, settings, elapsed):
    usable = all(entry["completed"] for entry in benchmarks.values())
    bootstrap = math.ceil(settings.draws / benchmarks["bootstrap"]["draws"]) + 1

    def projection(count):
        return projected_time(benchmarks, jobs, dict(ordinary=5, double=15,
                                                    permutation=5 * count, bootstrap=bootstrap))

    count = max((n for n in range(settings.permutation_limit + 1)
                 if elapsed + 1.25 * projection(n) <= settings.seconds), default=0) if usable else 0
    projected = projection(count)
    guarded = elapsed + 1.25 * projected
    budget = guarded <= settings.seconds
    return dict(permutations=count, projected_remaining_seconds=projected, guarded_elapsed_seconds=guarded,
                benchmark_usable=usable, budget_pass=budget, passed=usable and budget)


def verify_qualification(record, context, settings, task, dimensions):
    verify_metadata(record, context["signature"], "qualification", task, dimensions)
    flags = {"benchmark_usable", "budget_pass", "passed"}
    seconds = {"elapsed_seconds", "projected_remaining_seconds", "guarded_elapsed_seconds"}
    if (set(record) != {"signature", "artifact_type", "task", "dimensions", "benchmarks",
                       "jobs", "permutations", "cap_seconds"} | flags | seconds
            or any(type(record[k]) is not bool for k in flags)
            or any(not finite_number(record[k]) or record[k] < 0 for k in seconds)
            or type(record["jobs"]) is not int or record["jobs"] != context["jobs"]
            or type(record["cap_seconds"]) is not int or record["cap_seconds"] != settings.seconds
            or type(record["permutations"]) is not int
            or not 0 <= record["permutations"] <= settings.permutation_limit):
        raise RuntimeError("invalid qualification schema")
    benchmarks = record["benchmarks"]
    if not isinstance(benchmarks, dict) or benchmarks.keys() != dimensions.keys():
        raise RuntimeError("invalid qualification benchmarks")
    for name, entry in benchmarks.items():
        extra = "draws" if name == "bootstrap" else "convergence"
        if not isinstance(entry, dict) or entry.keys() != TIMING_FIELDS | {"completed", extra}:
            raise RuntimeError("invalid qualification benchmark fields")
        verify_timing({key: entry[key] for key in TIMING_FIELDS})
        if type(entry["completed"]) is not bool:
            raise RuntimeError("invalid qualification completion flag")
        if name == "bootstrap":
            if type(entry["draws"]) is not int or entry["draws"] != dimensions[name][0]:
                raise RuntimeError("invalid qualification draw count")
        else:
            counts = entry["convergence"]
            if (not isinstance(counts, dict) or counts.keys() != CONVERGENCE_COUNTS | {"design_failed"}
                    or type(counts["design_failed"]) is not bool
                    or any(type(counts[k]) is not int or counts[k] < 0 for k in CONVERGENCE_COUNTS)):
                raise RuntimeError("invalid qualification convergence fields")
            if counts["design_failed"] and entry["completed"]:
                raise RuntimeError("qualification reports a skipped benchmark as complete")
    expected = qualification_projection(benchmarks, context["jobs"], settings, record["elapsed_seconds"])
    if any((not math.isclose(record[key], value, rel_tol=0, abs_tol=PROJECTION_TOL_SECONDS)
            if key in seconds else record[key] != value) for key, value in expected.items()):
        raise RuntimeError("inconsistent qualification decision")


def synthetic_assignments(pid):
    y = np.empty(len(pid), dtype=int)
    for rows in units(pid):
        y[rows] = np.arange(len(rows)) % 2
    return y


def benchmark_fit(table, task, settings, deadline):
    start, cpu = time.monotonic(), time.process_time()
    result = evaluate_task(table, task, settings, deadline)
    kind, fold, index = task
    _, _, rows = partitions(table, fold, index if kind == "double" else None)
    arms = ARMS if kind == "ordinary" else (
        ("G", result.get("comparison")) if kind == "double" else ("G",))
    completed = np.isfinite(task_scores(result, arms, len(rows))).all()
    summary = convergence_summary(result)
    convergence = {key: summary.get(key, 0) for key in CONVERGENCE_COUNTS}
    convergence["design_failed"] = "design_failure" in summary
    fold_evaluation = None
    if kind == "ordinary":
        fold_evaluation = FoldEvaluation(table, fold, result, settings, synthetic=True)
        list(speaker_counts(result.get("speaker_neighbors", {}), fold_evaluation.y))
        completed &= set(fold_evaluation.control_valid) == {*MISMATCHES, "J"}
        completed &= all(valid.all() for valid in fold_evaluation.control_valid.values())
        completed &= set(result.get("speaker_neighbors", {})) == {"Baichuan", "WavLM"}
        completed &= np.isfinite(fold_evaluation.density).all()
    else:
        pid = table.pid[rows]
        pairs = Pairs(pid, synthetic_assignments(pid), table.duration[rows])
        pairs.totals(task_scores(result, arms, len(rows)), np.ones(len(rows), dtype=bool))
        completed &= kind != "double" or result.get("comparison") in ADDITIVE
    return dict(**measure(start, cpu), convergence=convergence, completed=bool(completed)), fold_evaluation


def qualify(table, output, settings, context):
    path = output / "qualification_E11.json"
    benchmark_size = min(settings.batch, settings.draws)
    task = [list(key) for key in BENCHMARK_TASKS] + [[0, benchmark_size]]
    dimensions = {key[0]: fit_dimensions(table, key, settings) for key in BENCHMARK_TASKS}
    dimensions["bootstrap"] = [benchmark_size, len(CONTRASTS)]
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        verify_qualification(record, context, settings, task, dimensions)
        return record
    if experiment_artifacts(output):
        raise RuntimeError("orphan E11 artifacts without qualification")
    deadline = context["started"] + settings.seconds
    jobs = context["jobs"]
    report = {}
    for key in BENCHMARK_TASKS:
        report[key[0]], evaluation = benchmark_fit(table, key, settings, deadline)
        if key[0] == "ordinary":
            fold = evaluation
    start, cpu = time.monotonic(), time.process_time()
    evaluation_batch([fold] * 5, 0, benchmark_size, deadline)
    report["bootstrap"] = dict(**measure(start, cpu), draws=benchmark_size,
                               completed=report["ordinary"]["completed"])
    elapsed = time.time() - context["started"]
    record = dict(artifact_metadata(context["signature"], "qualification", task, dimensions),
                  benchmarks=report, elapsed_seconds=elapsed, jobs=jobs, cap_seconds=settings.seconds,
                  **qualification_projection(report, jobs, settings, elapsed))
    verify_qualification(record, context, settings, task, dimensions)
    save_json(path, record)
    return record


def bootstrap_only(folds, start, size, deadline):
    began, cpu = time.monotonic(), time.process_time()
    values = evaluation_batch(folds, start, size, deadline)[0]
    return values, measure(began, cpu)


def load_artifact(path, metadata, fit_set=None):
    record = joblib.load(path)
    verify_metadata(record, **metadata)
    verify_payload_digest(record)
    if record.get("fit_set") != fit_set:
        raise RuntimeError("bootstrap artifact does not match the verified fit set")
    return record["payload"], record["payload_digest"]


def save_artifact(path, metadata, payload, **binding):
    record = with_payload_digest(dict(artifact_metadata(**metadata), payload=payload, **binding))
    save_checkpoint(path, record)
    return record["payload_digest"]


def fit_set_digest(paths, digests):
    return hashlib.sha256(json.dumps([(key, digests[key]) for key in paths]).encode()).hexdigest()


def verify_batch(payload, dimensions):
    values, timing = payload
    if np.shape(values) != tuple(dimensions):
        raise RuntimeError("bootstrap artifact has invalid draw dimensions")
    verify_timing(timing)


def run(table, output, jobs, permutations, manifest, settings=Settings(), mode="run", started=None,
        coverage=None, start_record=None):
    started = time.time() if started is None else started
    manifest = dict(manifest, amendment_sha256=sha256(AMENDMENT))
    final_path = output / "results_E11.json"
    with ExitStack() as stack:
        if start_record is None:
            stack.enter_context(directory_lock(output))
            start_record = experiment_start(output, started, jobs)
        deadline = start_record["started"] + settings.seconds
        stack.enter_context(watch_deadline(deadline))
        stack.enter_context(threadpool_limits(limits=1))
        if final_path.exists() and (output / ".e11-context.joblib").exists():
            raise FileExistsError("results_E11.json already exists")
        expected_coverage = coverage_summary(table, settings)
        if coverage is not None and coverage != expected_coverage:
            raise RuntimeError("supplied coverage does not match the input table")
        coverage = expected_coverage
        context = checkpoint_context(output, table, manifest, settings, start_record)
        signature = context["signature"]
        qualification = qualify(table, output, settings, context)
        count = qualification["permutations"]
        if permutations is not None and permutations != count:
            raise RuntimeError("--permutations must equal the frozen budget-selected count")
        paths = {key: output / ("fit_%s_%d_%d.joblib" % key)
                 for key in tasks_for("ordinary", "double", "permutation", permutations=count)}
        batches = {start: output / f"bootstrap_{start:05d}.joblib"
                   for start in range(0, settings.draws, settings.batch)}
        batch_sizes = {start: min(settings.batch, settings.draws - start) for start in batches}
        diagnostic_path = output / "fit_diagnostics_E11.json"
        existing = experiment_artifacts(output) - {output / "qualification_E11.json"}
        if (existing - {*paths.values(), *batches.values(), diagnostic_path}
                or (existing and not qualification["passed"])):
            raise RuntimeError("unexpected E11 artifacts for this run")
        fit_info = {key: dict(signature=signature, kind="fit", task=list(key),
                              dimensions=fit_dimensions(table, key, settings)) for key in paths}
        batch_info = {start: dict(signature=signature, kind="bootstrap",
                                  task=[start, start + size], dimensions=[size, len(CONTRASTS)])
                      for start, size in batch_sizes.items()}
        records, fit_digests = {}, {}
        for key, path in paths.items():
            if path.exists():
                records[key], fit_digests[key] = load_artifact(path, fit_info[key])
                verify_fit(records[key], key, fit_info[key]["dimensions"])
        draws = {}
        has_batches = any(path.exists() for path in batches.values())
        if (has_batches or diagnostic_path.exists()) and len(records) != len(paths):
            raise RuntimeError("E11 outcomes have incomplete fit checkpoints")
        if has_batches and not diagnostic_path.exists():
            raise RuntimeError("bootstrap artifacts lack fitting diagnostics")
        fit_set = fit_set_digest(paths, fit_digests) if has_batches else None
        for start, path in batches.items():
            if path.exists():
                draws[start], _ = load_artifact(path, batch_info[start], fit_set)
                verify_batch(draws[start], batch_info[start]["dimensions"])
        diagnostic = None
        if diagnostic_path.exists():
            diagnostic = dict(artifact_metadata(signature, "fit_diagnostics", list(map(list, paths)),
                                                dict(tasks=len(paths), folds=len(FOLDS))),
                              fits=task_reports({key: records[key] for key in paths}, True), coverage=coverage)
            if json.loads(diagnostic_path.read_text(encoding="utf-8")) != diagnostic:
                raise RuntimeError("fit diagnostics do not match this run")
        if mode == "qualify" or not qualification["passed"]:
            return qualification
        pending = {kind: sum(key[0] == kind and not path.exists() for key, path in paths.items())
                   for kind in ("ordinary", "double", "permutation")}
        pending["bootstrap"] = sum(not path.exists() for path in batches.values()) + 1
        projected = projected_time(qualification["benchmarks"], jobs, pending)
        if time.time() + 1.25 * projected > deadline:
            raise RuntimeError("remaining checkpoint work exceeds the guarded time budget")
        calls = ((tagged, (evaluate_task, key, table, key, settings, deadline))
                 for key in paths if key not in records)
        for key, value in workers(jobs, output, calls, deadline):
            verify_fit(value, key, fit_info[key]["dimensions"])
            fit_digests[key] = save_artifact(paths[key], fit_info[key], value)
            records[key] = value
        records = {key: records[key] for key in paths}
        fit_set = fit_set_digest(paths, fit_digests)
        if diagnostic is None:
            diagnostic = dict(artifact_metadata(signature, "fit_diagnostics", list(map(list, paths)),
                                                dict(tasks=len(paths), folds=len(FOLDS))),
                              fits=task_reports(records, True), coverage=coverage)
            save_json(diagnostic_path, diagnostic)
        folds = [FoldEvaluation(table, fold, records["ordinary", fold, -1], settings) for fold in FOLDS]
        calls = ((tagged, (bootstrap_only, start, folds, start, batch_sizes[start],
                           deadline)) for start in batches if start not in draws)
        for start, value in workers(jobs, output, calls, deadline):
            verify_batch(value, batch_info[start]["dimensions"])
            save_artifact(batches[start], batch_info[start], value, fit_set=fit_set)
            draws[start] = value
        boot = np.concatenate([draws[start][0] for start in batches])
        point = evaluation_batch(folds, 0, 1, deadline, point=True)
        provenance = dict(manifest, run_signature=signature, input_digest=context["inputs"],
                          bootstrap_draws=settings.draws, mappings=settings.mappings,
                          date_utc=datetime.now(timezone.utc).isoformat(), output_directory=str(output),
                          workers=jobs)
        result = aggregate(table, records, coverage, point, boot, count, provenance, qualification,
                           time.time() - context["started"])
        result["timing"]["bootstrap_worker_cpu_seconds"] = sum(d[1]["cpu_seconds"] for d in draws.values())
        result["timing"]["largest_bootstrap_worker_peak_rss_bytes"] = max(
            (d[1]["process_peak_rss_bytes"] or 0 for d in draws.values()), default=0)
        check_deadline(deadline)
        save_json(final_path, result)
        return result


def build_manifest(args):
    directory = Path(__file__).resolve().parent
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=directory, capture_output=True, text=True,
                            check=False)
    return dict(
        experiment="E11-AT-B1", dataset="MDPE development", dataset_version="frozen E1-aligned development",
        git_commit=commit.stdout.strip() if commit.returncode == 0 else "NOT VERIFIED",
        protocol_sha256=sha256(PROTOCOL), amendment_sha256=sha256(AMENDMENT),
        table_sha256=sha256(args.table), split_sha256=sha256(args.split),
        code_sha256={p.name: sha256(p) for p in (Path(__file__), directory / "e10_text_acoustic.py",
                                               directory / "e9_audio_increment.py", E1)},
        seeds=dict(fits=FIT_SEED, corruptions=CORRUPTION_SEED, bootstrap=BOOT_SEED),
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      scikit_learn=sklearn.__version__, joblib=joblib.__version__),
        hardware=dict(cpu=platform.processor() or platform.machine(), threads_per_worker=1, gpu=0),
        split="five frozen outer folds, SHA-256 calibration allocation, three GroupKFold inner folds",
        preprocessing="E9 train-only imputation and scaling, E10 nuisance, signed PCA and clipped h",
        model="frozen E11-AT-B1 arms and controls",
        notes="Development-only, conditional on fitted splits. Gaussian EDF adds interior variance-component "
              "counts to mean-model ridge EDF. Bilinear EDF is computed on the fitted rank tangent space.")


def main(argv=None):
    return cli(argv, time.time())


def cli(argv, started):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("table", "split", "text", "labels", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mode", choices=("preflight", "qualify", "run"), required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--permutations", type=int, choices=range(40),
                        help="assert the count selected by the frozen time-budget rule")
    args = parser.parse_args(argv)
    try:
        with ExitStack() as stack:
            if args.mode != "preflight":
                stack.enter_context(directory_lock(args.output))
                start_record = experiment_start(args.output, started, args.jobs)
                started = start_record["started"]
                if (args.output / "results_E11.json").exists():
                    raise FileExistsError("results_E11.json already exists")
            stack.enter_context(watch_deadline(started + Settings().seconds))
            stack.enter_context(threadpool_limits(limits=1))
            table = read_table(args.table, args.split, args.text)
            if args.mode == "preflight":
                print(json.dumps(preflight(table), allow_nan=False, indent=2))
                return 0
            table = read_labels(table, args.labels)
            manifest = build_manifest(args)
            result = run(table, args.output, args.jobs, args.permutations, manifest, mode=args.mode,
                         start_record=start_record)
        if "benchmarks" in result:
            print(json.dumps(result, allow_nan=False, indent=2))
            return 0 if result["passed"] else 1
        print("Wrote results_E11.json")
        return 0
    except (DesignError, RuntimeError, TimeoutError, FileExistsError) as exc:
        parser.exit(1, f"E11 stopped: {exc}\n")
    except (OSError, ValueError, KeyError, IndexError, StopIteration, csv.Error):
        parser.exit(1, "E11 stopped: input, checkpoint or numerical validation failed\n")


if __name__ == "__main__":
    raise SystemExit(main())
