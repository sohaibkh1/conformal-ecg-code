# methods from other papers, run on this study's saved scores after the results were known
import dataclasses
import math
from fractions import Fraction

import numpy as np
from scipy.stats import beta
from sklearn.cluster import KMeans

from . import conformal

ALPHA = 0.10
SPLIT_SEED = 20261207
N_SPLITS = 100
GAMMAS = (0.3, 0.5, 0.7, 0.9)
CLUSTERS = (1, 2, 3, 4)
# the quantile levels that describe each diagnosis for clustering, as in Ding et al. with 1 - alpha = 0.9
LEVELS = (Fraction(1, 2), Fraction(3, 5), Fraction(7, 10), Fraction(4, 5), Fraction(9, 10))
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99, 0.999, 1.0)
WEIGHT_STEP = Fraction(1, 10000)
MATCH_LEVEL = (0.40, 0.04)
DELTA = 0.05
TARGET_MISS = 0.10


# clustered calibration (Ding, Angelopoulos, Bates, Jordan and Tibshirani 2023)

def smallest_usable(alpha=ALPHA):
    return round(1 / min(alpha, 0.1)) - 1


def tuning_rule(n_calibration, alpha=ALPHA):
    """The paper's choice of the share used for clustering and of the number of clusters."""
    n_alpha = smallest_usable(alpha)
    n_tilde = max(int(n_calibration.min()), n_alpha)
    k = int((n_calibration >= n_tilde).sum())
    gamma = k / (75 + k)
    return {"n_min": int(n_calibration.min()), "n_alpha": n_alpha, "n_tilde": n_tilde, "classes": k,
            "gamma": gamma, "clusters": math.floor(gamma * n_tilde / 2)}


def quantile(values, level):
    return float(conformal.conformal_threshold(values, 1 - level))


def clustered(layer, s9, y9, gamma, n_clusters, seed, alpha=ALPHA):
    """Positive thresholds pooled within clusters of diagnoses; negatives keep the layer's own.
    A diagnosis too small to cluster falls back to one threshold from all rare positives pooled."""
    rng = np.random.default_rng(seed)
    n_records, m = s9.shape
    first = np.zeros(n_records, bool)
    first[rng.permutation(n_records)[:math.floor(gamma * n_records)]] = True
    second = ~first
    nonconformity = 1.0 - s9
    counts = (y9 & first[:, None]).sum(0)
    usable = [j for j in range(m) if counts[j] >= smallest_usable(alpha)]
    cluster = np.full(m, -1)
    k = min(n_clusters, len(usable))
    if k >= 1:
        z = np.array([[quantile(nonconformity[first & y9[:, j], j], float(t)) for t in LEVELS] for j in usable])
        fit = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(z, sample_weight=np.sqrt(counts[usable]))
        cluster[usable] = fit.labels_
    pooled = {c: np.concatenate([nonconformity[second & y9[:, j], j] for j in range(m) if cluster[j] == c])
              for c in set(cluster.tolist())}
    fallback = float(conformal.conformal_threshold(
        np.concatenate([nonconformity[second & y9[:, j], j] for j in range(m)]), alpha))
    q_pos = np.array([fallback if cluster[j] == -1 else float(conformal.conformal_threshold(pooled[cluster[j]], alpha))
                      for j in range(m)])
    return dataclasses.replace(layer, q_pos=q_pos, calibrated_pos=np.isfinite(q_pos)), cluster, k


# interpolated thresholds (Ding, Fermanian and Salmon 2026, Interp-Q)

def interpolate(layer, marginal, weight):
    return dataclasses.replace(layer, q_pos=weight * layer.q_pos + (1 - weight) * marginal.q_pos,
                               q_neg=weight * layer.q_neg + (1 - weight) * marginal.q_neg)


def share_flagged(thresholds, scores):
    return float(conformal.flagged(conformal.apply(thresholds, scores)).any(axis=1).mean())


def matched_weight(layer, marginal, s9, target, step=WEIGHT_STEP):
    """Back off from the layer until fold 9's share of records sent to review would fall below the target;
    the weight kept is the last one that still sends at least that share."""
    n = 0
    while True:
        w_next = float(1 - (n + 1) * step)
        if w_next <= 0 or share_flagged(interpolate(layer, marginal, w_next), s9) < target:
            break
        n += 1
    return float(1 - n * step)


# an exact binomial bound on each diagnosis's miss rate (the kind of guarantee in El Allam and Hamlich's abstract)

def upper_bound(misses, n, delta):
    """One sided Clopper Pearson upper bound on a miss rate at confidence 1 - delta."""
    return 1.0 if misses >= n else float(beta.ppf(1 - delta, misses + 1, n - misses))


def positives_needed(delta, misses=0, target=TARGET_MISS):
    n = misses + 1
    while upper_bound(misses, n, delta) > target:
        n += 1
    return n
