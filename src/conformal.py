import dataclasses
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

ALPHA_POSITIVE = 0.10
ALPHA_NEGATIVE = 0.01

# a prediction set is stored as one code: bit 1 is "yes", bit 2 is "no"
EMPTY = 0
YES = 1
NO = 2
BOTH = 3
SET_NAMES = {EMPTY: "{}", YES: "{yes}", NO: "{no}", BOTH: "{yes, no}"}


def conformal_rank(n, alpha):
    """Rank of the threshold among n sorted calibration scores, in exact arithmetic."""
    a = Fraction(alpha).limit_denominator(10**6)
    if n < 0 or not 0 < a < 1:
        raise ValueError(f"need n >= 0 and 0 < alpha < 1, got n {n}, alpha {alpha}")
    return n + 1 - math.floor((n + 1) * a)


def conformal_threshold(nonconformity, alpha, axis=-1):
    x = np.moveaxis(np.asarray(nonconformity, dtype=np.float64), axis, -1)
    n = x.shape[-1]
    k = conformal_rank(n, alpha)
    # too few scores for this alpha: no finite threshold
    if k > n:
        return np.full(x.shape[:-1], np.inf)
    return np.partition(x, k - 1, axis=-1)[..., k - 1]


@dataclass(frozen=True)
class Thresholds:
    statements: tuple
    q_pos: np.ndarray
    q_neg: np.ndarray
    n_pos: np.ndarray
    n_neg: np.ndarray
    calibrated_pos: np.ndarray
    calibrated_neg: np.ndarray
    alpha_pos: float
    alpha_neg: float


def check_scores(scores):
    s = np.asarray(scores)
    if s.ndim != 2 or not np.issubdtype(s.dtype, np.floating):
        raise ValueError(f"scores must be a 2-D float array, got shape {s.shape}, dtype {s.dtype}")
    s = s.astype(np.float64)
    # sigmoid outputs only, never logits
    if not np.all(np.isfinite(s)) or s.min() < 0 or s.max() > 1:
        raise ValueError("scores must be finite and lie in [0, 1]")
    return s


def check_labels(labels, shape):
    y = np.asarray(labels)
    if y.shape != shape or not np.all((y == 0) | (y == 1)):
        raise ValueError(f"labels must be 0 or 1 with shape {shape}, got shape {y.shape}")
    return y.astype(bool)


def fit(scores, labels, statements, alpha_pos=ALPHA_POSITIVE, alpha_neg=ALPHA_NEGATIVE):
    """One threshold from the positives and one from the negatives of each statement."""
    s = check_scores(scores)
    y = check_labels(labels, s.shape)
    statements = tuple(statements)
    if len(statements) != s.shape[1]:
        raise ValueError(f"{len(statements)} statement names for {s.shape[1]} score columns")
    m = s.shape[1]
    q_pos, q_neg = np.empty(m), np.empty(m)
    for j in range(m):
        # nonconformity is one minus the score for positives and the score for negatives
        q_pos[j] = conformal_threshold(1.0 - s[y[:, j], j], alpha_pos)
        q_neg[j] = conformal_threshold(s[~y[:, j], j], alpha_neg)
    return Thresholds(
        statements=statements,
        q_pos=q_pos, q_neg=q_neg,
        n_pos=y.sum(axis=0), n_neg=(~y).sum(axis=0),
        calibrated_pos=np.isfinite(q_pos), calibrated_neg=np.isfinite(q_neg),
        alpha_pos=float(alpha_pos), alpha_neg=float(alpha_neg),
    )


def apply(thresholds, scores):
    """Set codes for a (records, statements) score matrix."""
    s = check_scores(scores)
    if s.shape[1] != len(thresholds.statements):
        raise ValueError(f"{s.shape[1]} score columns, thresholds fitted on {len(thresholds.statements)}")
    # a score equal to the threshold is inside the set
    yes = (1.0 - s) <= thresholds.q_pos
    no = s <= thresholds.q_neg
    return (yes.astype(np.int8) + 2 * no.astype(np.int8)).astype(np.int8)


def save_thresholds(thresholds, path):
    fields = {f.name: np.asarray(getattr(thresholds, f.name)) for f in dataclasses.fields(thresholds)}
    np.savez(path, **fields)


def load_thresholds(path):
    with np.load(path) as z:
        fields = {k: z[k] for k in z.files}
    fields["statements"] = tuple(str(s) for s in fields["statements"])
    fields["alpha_pos"], fields["alpha_neg"] = float(fields["alpha_pos"]), float(fields["alpha_neg"])
    return Thresholds(**fields)


def contains_yes(sets):
    return (np.asarray(sets) & YES) != 0


def contains_no(sets):
    return (np.asarray(sets) & NO) != 0


def flagged(sets):
    # {} and {yes, no} both go to manual review
    sets = np.asarray(sets)
    return (sets == EMPTY) | (sets == BOTH)


def score_band(thresholds):
    """Per statement, the scores answered {no}, flagged and {yes}; when the edges do not cross, no score gives {}."""
    lower, upper = 1.0 - thresholds.q_pos, thresholds.q_neg
    return [{"statement": s, "no_below": float(lo), "yes_above": float(hi), "is_band": bool(lo <= hi)}
            for s, lo, hi in zip(thresholds.statements, lower, upper)]
