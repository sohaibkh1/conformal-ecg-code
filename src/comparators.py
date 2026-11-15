import dataclasses
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.special import expit

from . import conformal

MARGINAL_ALPHA = 0.10
CLIP_LOW = 2.0 ** -24
CLIP_HIGH = 1.0 - 2.0 ** -24
MAX_NEWTON_STEPS = 200
GRADIENT_TOLERANCE = 1e-8


def marginal_fit(scores, labels, statements, alpha=MARGINAL_ALPHA):
    """One pooled threshold per statement, used for both classes."""
    s = conformal.check_scores(scores)
    y = conformal.check_labels(labels, s.shape)
    q = np.asarray(conformal.conformal_threshold(np.where(y, 1.0 - s, s), alpha, axis=0), dtype=np.float64)
    return conformal.Thresholds(
        statements=tuple(statements),
        q_pos=q, q_neg=q.copy(),
        n_pos=y.sum(axis=0), n_neg=(~y).sum(axis=0),
        calibrated_pos=np.isfinite(q), calibrated_neg=np.isfinite(q),
        alpha_pos=float(alpha), alpha_neg=float(alpha),
    )


def platt_logit(scores):
    # keeps the logit finite at scores of exactly 0 or 1
    s = np.clip(np.asarray(scores, dtype=np.float64), CLIP_LOW, CLIP_HIGH)
    return np.log(s) - np.log1p(-s)


def negative_log_likelihood(x, y, a, b):
    eta = a * x + b
    return float(np.logaddexp(0.0, np.where(y, -eta, eta)).sum())


def platt_fit(x, y):
    """Slope and intercept of an unpenalised logistic fit on one logit column."""
    pos, neg = x[y], x[~y]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("Platt fit needs both classes")
    if pos.min() >= neg.max() or pos.max() <= neg.min():
        raise ValueError("Platt fit: the classes are separated, no finite fit exists")
    a, b = 1.0, 0.0
    current = negative_log_likelihood(x, y, a, b)
    for _ in range(MAX_NEWTON_STEPS):
        p = expit(a * x + b)
        r = p - y
        grad_a, grad_b = float((r * x).sum()), float(r.sum())
        if max(abs(grad_a), abs(grad_b)) <= GRADIENT_TOLERANCE * len(x):
            break
        v = p * (1.0 - p)
        h_aa, h_ab, h_bb = float((v * x * x).sum()), float((v * x).sum()), float(v.sum())
        det = h_aa * h_bb - h_ab * h_ab
        if not det > 0:
            raise ValueError("Platt fit: singular Hessian")
        step_a = (h_bb * grad_a - h_ab * grad_b) / det
        step_b = (h_aa * grad_b - h_ab * grad_a) / det
        # halve the Newton step until the loss stops rising
        size = 1.0
        while True:
            trial = negative_log_likelihood(x, y, a - size * step_a, b - size * step_b)
            if trial <= current or size < 1e-10:
                break
            size /= 2.0
        a, b, current = a - size * step_a, b - size * step_b, trial
    else:
        raise ValueError("Platt fit: Newton did not converge")
    if not a > 0:
        raise ValueError(f"Platt fit: slope {a} is not positive")
    return a, b


def platt_map(a, b, scores):
    return expit(a * platt_logit(scores) + b)


def signed_squared_mcc(tp, fp, tn, fn):
    # exact fraction ordered like MCC, so ties are exact
    numerator = tp * tn - fp * fn
    denominator = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if denominator == 0:
        return Fraction(0)
    return (1 if numerator >= 0 else -1) * Fraction(numerator * numerator, denominator)


def mcc_threshold(scores, labels):
    """Lowest threshold t with the highest MCC, predicting positive when score >= t."""
    s = scores.astype(np.float64)
    y = labels.astype(bool)
    candidates = np.unique(s)
    pos, neg = np.sort(s[y]), np.sort(s[~y])
    true_pos = len(pos) - np.searchsorted(pos, candidates, "left")
    false_pos = len(neg) - np.searchsorted(neg, candidates, "left")
    best, best_j = None, None
    for j in range(len(candidates)):
        tp, fp = int(true_pos[j]), int(false_pos[j])
        value = signed_squared_mcc(tp, fp, len(neg) - fp, len(pos) - tp)
        if best is None or value > best:
            best, best_j = value, j
    return float(candidates[best_j])


def mcc_ties(scores, labels, t):
    """How many thresholds share the highest MCC, and whether MCC has a zero denominator at t."""
    s = scores.astype(np.float64)
    y = labels.astype(bool)
    candidates = np.unique(s)
    pos, neg = np.sort(s[y]), np.sort(s[~y])
    true_pos = len(pos) - np.searchsorted(pos, candidates, "left")
    false_pos = len(neg) - np.searchsorted(neg, candidates, "left")
    values = [signed_squared_mcc(int(tp), int(fp), len(neg) - int(fp), len(pos) - int(tp))
              for tp, fp in zip(true_pos, false_pos)]
    j = int(np.searchsorted(candidates, t))
    tp, fp = int(true_pos[j]), int(false_pos[j])
    tn, fn = len(neg) - fp, len(pos) - tp
    zero = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) == 0
    best = max(values)
    return sum(v == best for v in values), bool(zero)


def clip_counts(scores, labels):
    """Scores the clip moves, per statement: low positives, high positives, low negatives, high negatives."""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels).astype(bool)
    low, high = s < CLIP_LOW, s > CLIP_HIGH
    return (low & y).sum(axis=0), (high & y).sum(axis=0), (low & ~y).sum(axis=0), (high & ~y).sum(axis=0)


def band_width(p, p_t, n_to_flag):
    """Smallest half width around p_t that flags at least n_to_flag records."""
    if n_to_flag == 0:
        return -np.inf
    distance = np.sort(np.abs(p - p_t))
    candidates = np.unique(distance)
    n_inside = np.searchsorted(distance, candidates, "right")
    return float(candidates[int(np.searchsorted(n_inside, n_to_flag, "left"))])


def band_counts(p, p_t, w):
    """Records inside the band and records exactly on its edge."""
    if w == -np.inf:
        return 0, 0
    distance = np.abs(p - p_t)
    return int((distance <= w).sum()), int((distance == w).sum())


@dataclass(frozen=True)
class ProbabilityRule:
    statements: tuple
    a: np.ndarray
    b: np.ndarray
    t_raw: np.ndarray
    p_t: np.ndarray
    w: np.ndarray
    # counts reported beside the fit
    n_layer_flagged: np.ndarray = None
    n_flagged: np.ndarray = None
    n_on_edge: np.ndarray = None
    n_mcc_maximisers: np.ndarray = None
    mcc_zero: np.ndarray = None
    clip_low_pos: np.ndarray = None
    clip_high_pos: np.ndarray = None
    clip_low_neg: np.ndarray = None
    clip_high_neg: np.ndarray = None


def save_rule(rule, path):
    np.savez(path, **{f.name: np.asarray(getattr(rule, f.name)) for f in dataclasses.fields(rule)
                      if getattr(rule, f.name) is not None})


def load_rule(path):
    with np.load(path) as z:
        fields = {k: z[k] for k in z.files}
    fields["statements"] = tuple(str(s) for s in fields["statements"])
    return ProbabilityRule(**fields)


def layer_flagged_counts(thresholds, scores):
    return conformal.flagged(conformal.apply(thresholds, scores)).sum(axis=0)


def probability_fit(scores, labels, statements, n_to_flag):
    """Platt map, MCC threshold, and a band that flags at least as many records as the layer."""
    s = conformal.check_scores(scores)
    y = conformal.check_labels(labels, s.shape)
    m = s.shape[1]
    x = platt_logit(s)
    a, b, t_raw, p_t, w = (np.empty(m) for _ in range(5))
    n_flagged, n_on_edge, n_maximisers = (np.empty(m, dtype=np.int64) for _ in range(3))
    zero = np.empty(m, dtype=bool)
    for j in range(m):
        a[j], b[j] = platt_fit(x[:, j], y[:, j])
        t_raw[j] = mcc_threshold(s[:, j], y[:, j])
        n_maximisers[j], zero[j] = mcc_ties(s[:, j], y[:, j], t_raw[j])
        p_t[j] = platt_map(a[j], b[j], t_raw[j])
        p = platt_map(a[j], b[j], s[:, j])
        w[j] = band_width(p, p_t[j], int(n_to_flag[j]))
        n_flagged[j], n_on_edge[j] = band_counts(p, p_t[j], w[j])
    low_pos, high_pos, low_neg, high_neg = clip_counts(s, y)
    return ProbabilityRule(statements=tuple(statements), a=a, b=b, t_raw=t_raw, p_t=p_t, w=w,
                           n_layer_flagged=np.asarray(n_to_flag).astype(np.int64), n_flagged=n_flagged,
                           n_on_edge=n_on_edge, n_mcc_maximisers=n_maximisers, mcc_zero=zero,
                           clip_low_pos=low_pos, clip_high_pos=high_pos, clip_low_neg=low_neg, clip_high_neg=high_neg)


def probability_apply(rule, scores):
    """Set codes: YES or NO by the threshold, BOTH when the probability falls in the band."""
    s = conformal.check_scores(scores)
    if s.shape[1] != len(rule.statements):
        raise ValueError(f"{s.shape[1]} score columns, rule fitted on {len(rule.statements)}")
    p = platt_map(rule.a, rule.b, s)
    in_band = np.abs(p - rule.p_t) <= rule.w
    codes = np.where(p >= rule.p_t, conformal.YES, conformal.NO)
    return np.where(in_band, conformal.BOTH, codes).astype(np.int8)
