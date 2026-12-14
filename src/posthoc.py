# analyses made after the fold 10 and conversion results were known; they describe and judge nothing
import dataclasses
import math
from fractions import Fraction

import numpy as np

from . import comparators, conformal, evaluate, resample
from .data import fifth_percentile

COVERAGE_LINE = 0.80


# the rules on fold 10 at the layer's workload

def resample_rows(sets, y, patient_id, n_resamples=evaluate.N_BOOTSTRAP, seed=evaluate.BOOTSTRAP_SEED):
    """The rows of each patient resample the fold 10 evaluation used, so every difference is paired with it."""
    order, starts, counts = evaluate.patient_rows(patient_id)
    rng = np.random.default_rng(seed)
    draws = []
    while len(draws) < n_resamples:
        rows = evaluate.rows_of(rng.integers(0, len(counts), size=len(counts)), order, starts, counts)
        n_pos = y[rows].sum(0)
        automated = [((codes[rows] == conformal.YES) | (codes[rows] == conformal.NO)).sum(0) for codes in sets.values()]
        # the evaluation drew again in these cases, so they are skipped here too
        if (n_pos == 0).any() or (n_pos == len(rows)).any() or any((a == 0).any() for a in automated):
            continue
        draws.append(rows)
    return draws


def macro(sets, y):
    """Macro coverage, selective risk and abstention of one rule."""
    stats, n_automated = evaluate.rule_stats(sets, y)
    risk = np.where(n_automated > 0, stats["selective_risk"], np.nan)
    return np.array([stats["coverage"].mean(), np.nanmean(risk), stats["abstention"].mean()])


def paired(sets_a, sets_b, y, draws):
    """Rule a less rule b in macro coverage, selective risk and abstention, with percentile intervals."""
    observed = macro(sets_a, y) - macro(sets_b, y)
    resampled = np.array([macro(sets_a[r], y[r]) - macro(sets_b[r], y[r]) for r in draws])
    low, high = np.percentile(resampled, [2.5, 97.5], axis=0)
    return {k: [float(observed[i]), float(low[i]), float(high[i])]
            for i, k in enumerate(("coverage", "selective_risk", "abstention"))}


def rule_row(sets, y, names, floor):
    """One rule's figures: the macros, its automated answers, and how its lowest statements fare."""
    stats, n_automated = evaluate.rule_stats(sets, y)
    coverage = stats["coverage"]
    lowest = int(np.argmin(coverage))
    yes = sets == conformal.YES
    return {"abstention": float(stats["abstention"].mean()), "coverage": float(coverage.mean()),
            "selective_risk": float(np.nanmean(np.where(n_automated > 0, stats["selective_risk"], np.nan))),
            "automated_yes": int(yes.sum()), "automated_yes_right": int((yes & y).sum()),
            "false_yes": int((yes & ~y).sum()), "positives_no": int(((sets == conformal.NO) & y).sum()),
            "lowest": {"statement": names[lowest], "coverage": float(coverage[lowest])},
            "under_line": int((coverage < COVERAGE_LINE).sum()), "below_benchmark": int((coverage < floor).sum()),
            "coverage_per_statement": coverage.tolist(), "abstention_per_statement": stats["abstention"].tolist()}


def benchmarks(y9):
    return np.array([fifth_percentile(int(n)) for n in y9.sum(0)])


def top_scores_flagged(s9, s10, n_flagged):
    """Flags each statement's highest scores, as many as the layer flags on fold 9, and answers "no" to the rest."""
    cut = np.array([np.sort(s9[:, j])[len(s9) - int(n)] for j, n in enumerate(n_flagged)])
    return np.where(s10 >= cut, conformal.BOTH, conformal.NO).astype(np.int8)


def band_at_share(rule, s9, s10, share):
    """The probability band widened to flag the same share of fold 9 records on every statement."""
    p9 = comparators.platt_map(rule.a, rule.b, s9)
    count = math.ceil(Fraction(str(share)) * len(s9))
    w = np.array([comparators.band_width(p9[:, j], rule.p_t[j], count) for j in range(len(rule.statements))])
    return comparators.probability_apply(dataclasses.replace(rule, w=w), s10)


def band_shapes(rule, s9, s10, n_flagged):
    """The probability rule with its band measured four ways; each width flags the layer's fold 9 count."""
    p9, p10 = (comparators.platt_map(rule.a, rule.b, s) for s in (s9, s10))
    l9, l10 = (rule.a * comparators.platt_logit(s) + rule.b for s in (s9, s10))
    logit_t = np.log(rule.p_t) - np.log1p(-rule.p_t)
    distances = {
        "probability": (np.abs(p9 - rule.p_t), np.abs(p10 - rule.p_t)),
        "raw_score": (np.abs(s9 - rule.t_raw), np.abs(s10 - rule.t_raw)),
        "logit": (np.abs(l9 - logit_t), np.abs(l10 - logit_t)),
        # flags only records below the threshold, nearest first
        "below_threshold": (np.where(p9 < rule.p_t, rule.p_t - p9, np.inf), np.where(p10 < rule.p_t, rule.p_t - p10, np.inf)),
    }
    answers = np.where(p10 >= rule.p_t, conformal.YES, conformal.NO)
    out = {}
    for name, (d9, d10) in distances.items():
        w = np.array([np.sort(d9[:, j])[int(n) - 1] if n else -np.inf for j, n in enumerate(n_flagged)])
        out[name] = np.where(d10 <= w, conformal.BOTH, answers).astype(np.int8)
    return out


def pooled(sets, y):
    """Coverage and selective risk with the counts pooled over the statements."""
    automated = (sets == conformal.YES) | (sets == conformal.NO)
    wrong = ((sets == conformal.YES) & ~y) | ((sets == conformal.NO) & y)
    return np.array([1.0 - ((sets == conformal.NO) & y).sum() / y.sum(), wrong.sum() / automated.sum()])


def curve(points):
    """A rule's grid as (share answered automatically, coverage), sorted by the share."""
    xy = sorted((1 - p["abstention_macro"], p["coverage_macro"]) for p in points)
    return np.array([x for x, _ in xy]), np.array([c for _, c in xy])


def curve_gap(a, b, at):
    """Coverage of curve a less curve b at given shares, linear between grid points, and where the sign changes."""
    (xa, ya), (xb, yb) = a, b
    gap = lambda x: np.interp(x, xa, ya) - np.interp(x, xb, yb)
    low, high = max(xa[0], xb[0]), min(xa[-1], xb[-1])
    knots = np.unique(np.concatenate([xa, xb]))
    knots = knots[(knots >= low) & (knots <= high)]
    at = sorted(x for x in at if low <= x <= high)
    changes = []
    for lo, hi in zip(knots[:-1], knots[1:]):
        g_lo, g_hi = gap(lo), gap(hi)
        # the gap is linear between neighbouring knots
        if g_lo * g_hi < 0:
            changes.append(float(lo + (hi - lo) * g_lo / (g_lo - g_hi)))
    return {"at": [[float(x), float(gap(x))] for x in at], "sign_changes": changes}


# the conversion's output against PTB-XL's 100 Hz files

SPECTRUM_BANDS = ((0.5, 5), (5, 15), (15, 30), (30, 40), (40, 45))
LAG_FIT = (0.5, 40)
POWER_EDGES = (0.5, 20, 30, 35, 40, 45, 50.01)
INTERIOR = slice(20, resample.N_SAMPLES_OUT - 20)
WINDOW = np.hanning(INTERIOR.stop - INTERIOR.start)[:, None]
FREQUENCIES = np.fft.rfftfreq(INTERIOR.stop - INTERIOR.start, d=1.0 / 100)


def shift(x, ms, rate):
    """The record read ms milliseconds later, so a positive ms moves it earlier; the line through its ends moves too."""
    n = len(x)
    t = np.arange(n)[:, None]
    slope = (x[-1] - x[0]) / (n - 1)
    spectrum = np.fft.rfft(x - (x[0] + slope * t), axis=0)
    f = np.fft.rfftfreq(n, d=1.0 / rate)[:, None]
    moved = np.fft.irfft(spectrum * np.exp(2j * np.pi * f * ms / 1000.0), n=n, axis=0)
    return moved + x[0] + slope * (t + ms * rate / 1000.0)


def spectrum(x):
    """Windowed spectrum of each lead's interior, its mean removed."""
    part = x[INTERIOR] - x[INTERIOR].mean(axis=0)
    return np.fft.rfft(part * WINDOW, axis=0)


def band_power(x):
    """Power per lead in each band between POWER_EDGES, and in total from 0.5 Hz up."""
    p = np.abs(spectrum(x)) ** 2
    bands = [p[(FREQUENCIES >= lo) & (FREQUENCIES < hi)].sum(axis=0) for lo, hi in zip(POWER_EDGES[:-1], POWER_EDGES[1:])]
    return np.stack(bands + [p[FREQUENCIES >= POWER_EDGES[0]].sum(axis=0)])


def lags_ms(cross):
    """Delay of x behind y from the phase of their summed cross spectrum, per band and fitted over LAG_FIT."""
    f, phase, weight = FREQUENCIES[:, None], np.angle(cross), np.abs(cross)
    per_band = []
    for lo, hi in SPECTRUM_BANDS:
        m = (FREQUENCIES >= lo) & (FREQUENCIES < hi)
        per_band.append(-(weight[m] * phase[m] / (2 * np.pi * f[m])).sum(axis=0) / weight[m].sum(axis=0) * 1000)
    m = (FREQUENCIES >= LAG_FIT[0]) & (FREQUENCIES <= LAG_FIT[1])
    fitted = -(weight[m] * f[m] * phase[m]).sum(axis=0) / (weight[m] * f[m] ** 2).sum(axis=0) / (2 * np.pi) * 1000
    return np.array(per_band).T, fitted


def agreement(converted_mv, reference_uv):
    """Interior samples within 1 µV and exactly equal after rounding, and the summed absolute difference in µV."""
    z = converted_mv[INTERIOR] * 1000.0
    d = np.abs(np.round(z) - reference_uv[INTERIOR])
    return int((d <= 1).sum()), int((d == 0).sum()), float(np.abs(z - reference_uv[INTERIOR]).sum())


def sets_changed(layer, reference, variant, keep):
    """Per statement, the kept pairs whose set differs between two score matrices."""
    return ((conformal.apply(layer, reference) != conformal.apply(layer, variant)) & keep).sum(axis=0)


def coverage_change(layer, reference, variant, y, keep, columns):
    """Mean change in coverage over the given statements, on kept positives."""
    a, b = conformal.apply(layer, reference), conformal.apply(layer, variant)
    change = [(((b[:, j] != conformal.NO) & y[:, j] & keep[:, j]).sum()
               - ((a[:, j] != conformal.NO) & y[:, j] & keep[:, j]).sum()) / (y[:, j] & keep[:, j]).sum() for j in columns]
    return float(np.mean(change))


# coverage by sex and by age group on fold 10, groups fixed before any coverage was computed

AGE_CUTS = (60, 75)


def age_sex_groups(sex, age, cuts=AGE_CUTS):
    """Sex as PTB-XL codes it (0 male, 1 female); ages above 89 are stored as 300 and fall in the last group."""
    return {"male": sex == 0, "female": sex == 1, "under 60": age < cuts[0],
            "60 to 74": (age >= cuts[0]) & (age < cuts[1]), "75 and over": age >= cuts[1]}


def group_row(sets, y, in_group):
    """One rule's figures pooled over a group's rare positives, each positive counted once."""
    positives = y & in_group[:, None]
    negatives = ~y & in_group[:, None]
    n_positives = int(positives.sum())
    no = int(((sets == conformal.NO) & positives).sum())
    false_yes = int(((sets == conformal.YES) & negatives).sum())
    return {"records": int(in_group.sum()), "positives": n_positives, "coverage": 1 - no / n_positives,
            "coverage_yes": int((conformal.contains_yes(sets) & positives).sum()) / n_positives,
            "positives_no": no, "records_flagged": float(conformal.flagged(sets[in_group]).any(axis=1).mean()),
            "false_yes": false_yes, "wrong": false_yes + no, "wrong_per_100": 100 * (false_yes + no) / int(in_group.sum())}


# which set each rare positive receives

SET_NAMES = {"empty": conformal.EMPTY, "yes": conformal.YES, "no": conformal.NO, "both": conformal.BOTH}


def set_counts(sets, y):
    """For each statement, how many of its positives got each kind of set."""
    return {name: ((sets == code) & y).sum(0) for name, code in SET_NAMES.items()}


# further checks on folds 9 and 10 and on Georgia's scores

def rank_fractions(s9, y9, s10, y10):
    """Where each fold 10 positive falls among its statement's fold 9 positives, as a mid rank fraction."""
    out = []
    for j in range(y9.shape[1]):
        reference = np.sort(s9[y9[:, j], j])
        for v in s10[y10[:, j], j]:
            low, high = np.searchsorted(reference, v, "left"), np.searchsorted(reference, v, "right")
            out.append(((low + high) / 2 + 0.5) / (len(reference) + 1))
    return np.array(out)


def abstention_without_lowest(thresholds, s9, y9, single):
    """Abstention on fold 9 with each threshold set by its lowest positive moved to the second lowest."""
    lower, upper = 1.0 - thresholds.q_pos, thresholds.q_neg
    out = []
    for j in range(s9.shape[1]):
        edge = np.sort(s9[y9[:, j], j])[1] if single[j] else lower[j]
        out.append(float(((s9[:, j] >= edge) & (s9[:, j] <= upper[j])).mean()))
    return np.array(out)


def identical_rows(scores):
    """Each record's group of exactly equal score rows, and the size of each group."""
    _, group, size = np.unique(scores, axis=0, return_inverse=True, return_counts=True)
    return group.ravel(), size
