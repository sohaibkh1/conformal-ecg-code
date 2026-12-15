import math
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import norm

from src import comparators as C
from src import conformal

RESULTS = []


def mark(name, good, detail=""):
    RESULTS.append(bool(good))
    print(f"{'PASS' if good else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")


def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def synth(rng, n, m, prevalence=0.05, separation=1.5, decimals=None):
    """Synthetic float32 scores and labels, both classes in every column."""
    y = rng.random((n, m)) < prevalence
    y[0], y[1] = True, False
    s = expit(rng.normal(size=(n, m)) + separation * y - 2.0)
    if decimals is not None:
        s = np.round(s, decimals)
    return s.astype(np.float32), y


def round_trips(rng):
    names = [f"S{j}" for j in range(5)]
    s, y = synth(rng, 400, 5)
    layer = conformal.fit(s, y, names)
    marginal = C.marginal_fit(s, y, names)
    new, _ = synth(rng, 300, 5)
    # scores exactly on a threshold, so the saved values must be unrounded
    new[0] = (1.0 - layer.q_pos).astype(np.float32)
    new[1] = layer.q_neg.astype(np.float32)
    new[2] = marginal.q_neg.astype(np.float32)
    rule = C.probability_fit(s, y, names, C.layer_flagged_counts(layer, s))
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        same, hits = True, 0
        for label, th in (("layer", layer), ("marginal", marginal)):
            conformal.save_thresholds(th, d / f"{label}.npz")
            back = conformal.load_thresholds(d / f"{label}.npz")
            same &= np.array_equal(conformal.apply(th, new), conformal.apply(back, new))
            same &= back.statements == tuple(names) and isinstance(back.alpha_pos, float)
            same &= np.array_equal(back.q_pos, th.q_pos) and np.array_equal(back.q_neg, th.q_neg)
            same &= np.array_equal(back.n_pos, th.n_pos) and back.calibrated_neg.dtype == np.bool_
            sd = new.astype(np.float64)
            hits += int(((1.0 - sd) == th.q_pos).sum() + (sd == th.q_neg).sum())
        mark("round trip, layer and marginal", same and hits > 0, f"{hits} scores exactly on a threshold")
        C.save_rule(rule, d / "rule.npz")
        back = C.load_rule(d / "rule.npz")
        same = np.array_equal(C.probability_apply(rule, new), C.probability_apply(back, new))
        same &= np.array_equal(back.w, rule.w) and np.array_equal(back.a, rule.a)
        mark("round trip, probability rule", same)


def marginal_rank(rng):
    good = True
    for _ in range(30):
        n = int(rng.integers(9, 2200))
        s, y = synth(rng, n, 2)
        th = C.marginal_fit(s, y, ("a", "b"))
        sd = s.astype(np.float64)
        pooled = np.sort(np.where(y, 1.0 - sd, sd), axis=0)
        k = conformal.conformal_rank(n, 0.10)
        good &= np.array_equal(th.q_pos, pooled[k - 1]) and np.array_equal(th.q_pos, th.q_neg)
        good &= bool(th.calibrated_pos.all() and th.calibrated_neg.all())
        good &= th.alpha_pos == 0.10 and th.alpha_neg == 0.10
        good &= np.array_equal(th.n_pos + th.n_neg, np.array([n, n]))
    s, y = synth(rng, 8, 1)
    low = C.marginal_fit(s, y, ("a",))
    good &= bool(np.isinf(low.q_pos[0]) and not low.calibrated_pos[0] and not low.calibrated_neg[0])
    mark("marginal rank", good, f"rank at the fold 9 size, 2,146: {conformal.conformal_rank(2146, 0.10)}")


def draw_coverage(rng, n, draws, threshold):
    """Mean coverage of the true label for one test point per draw."""
    y = rng.random((n, draws)) < 0.3
    s = rng.random((n, draws)).astype(np.float64)
    th = threshold(s, y)
    y_new = rng.random((1, draws)) < 0.3
    sets = conformal.apply(th, rng.random((1, draws)))
    return float(np.where(y_new, conformal.contains_yes(sets), conformal.contains_no(sets)).mean())


def marginal_coverage(rng):
    draws = 100_000
    names = tuple(range(draws))
    worst = 0.0
    for n in range(9, 48):
        cov = draw_coverage(rng, n, draws, lambda s, y: C.marginal_fit(s, y, names))
        # the expected coverage in plain floats, independent of conformal_rank
        worst = max(worst, abs(cov - math.ceil((n + 1) * 0.9) / (n + 1)))
    mark("marginal coverage, n 9 to 47", worst <= 0.005, f"worst |diff| {worst:.5f}")

    def one_rank_low(s, y):
        k = conformal.conformal_rank(s.shape[0], 0.10) - 1
        q = np.partition(np.where(y, 1.0 - s, s), k - 1, axis=0)[k - 1]
        return conformal.Thresholds(names, q, q.copy(), None, None, None, None, 0.1, 0.1)
    gaps = [abs(draw_coverage(rng, n, draws, one_rank_low) - math.ceil((n + 1) * 0.9) / (n + 1))
            for n in (9, 19, 47)]
    mark("one rank too low misses the coverage", all(g > 0.005 for g in gaps), "|diff| " + ", ".join(f"{g:.5f}" for g in gaps))


def pooled_quantile(rng):
    # AUROC about 0.85
    separation, n, cols = 1.47, 2146, 400
    y = rng.random((n, cols)) < 0.01
    y[0] = True
    s = expit(rng.normal(size=(n, cols)) + separation * y - 3.5)
    th = C.marginal_fit(s, y, tuple(range(cols)))
    test = expit(rng.normal(size=(5000, cols)) + separation - 3.5)
    cov = float((conformal.apply(th, test) != conformal.NO).mean())
    tpr10 = float(1.0 - norm.cdf(norm.ppf(0.90) - separation))
    quantile = conformal.conformal_rank(n, 0.10) / (n + 1) / (1.0 - 0.01)
    tpr = float(1.0 - norm.cdf(norm.ppf(quantile) - separation))
    mark("marginal coverage of rare positives sits at the pooled quantile", abs(cov - tpr) <= 0.01,
         f"coverage {cov:.4f}, TPR there {tpr:.4f} (FPR {1 - quantile:.4f}), "
         f"TPR at 10% FPR {tpr10:.4f}, AUROC {norm.cdf(separation / 2 ** 0.5):.3f}")


def platt(rng):
    a0, b0 = 0.8, -0.5
    x = rng.normal(-2.0, 2.0, size=200_000)
    y = rng.random(x.size) < expit(a0 * x + b0)
    a, b = C.platt_fit(x, y)
    mark("Platt recovery", abs(a - a0) <= 0.02 and abs(b - b0) <= 0.02, f"a {a:.5f}, b {b:.5f}")
    from sklearn.linear_model import LogisticRegression
    worst = 0.0
    for _ in range(20):
        n = int(rng.integers(300, 3000))
        x = rng.normal(-3.0, 2.0, size=n)
        y = rng.random(n) < expit(rng.uniform(0.3, 1.5) * x + rng.uniform(-1.0, 2.0))
        y[0], y[1] = True, False
        a, b = C.platt_fit(x, y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lr = LogisticRegression(C=np.inf, tol=1e-10, max_iter=10_000).fit(x[:, None], y)
        worst = max(worst, abs(a - float(lr.coef_[0, 0])), abs(b - float(lr.intercept_[0])))
    mark("Platt equals scikit-learn with no penalty", worst <= 1e-4, f"worst |diff| {worst:.2e}")
    x = rng.normal(size=2000)
    backwards = rng.random(x.size) < expit(-1.0 * x)
    ordered = np.arange(100.0)
    split = ordered >= 50
    checks = (raises(lambda: C.platt_fit(x, backwards)), raises(lambda: C.platt_fit(ordered, split)),
              raises(lambda: C.platt_fit(ordered, ~split)), raises(lambda: C.platt_fit(ordered, np.ones(100, bool))))
    mark("Platt rejects a falling map, separated classes and one class", all(checks), f"{checks}")


def clip():
    top = float(np.nextafter(np.float32(1.0), np.float32(0.0)))
    s = np.array([[0.0], [1.0], [top], [C.CLIP_LOW], [0.5], [0.0], [1.0]])
    y = np.array([[1], [1], [1], [1], [0], [0], [0]], dtype=bool)
    x = C.platt_logit(s)[:, 0]
    want = np.log(C.CLIP_HIGH) - np.log1p(-C.CLIP_HIGH)
    counts = [int(c[0]) for c in C.clip_counts(s, y)]
    good = (x[0] == -want or abs(x[0] + want) < 1e-9) and abs(x[1] - want) < 1e-9
    good &= abs(x[2] - want) < 1e-9 and top == C.CLIP_HIGH and x[4] == 0.0
    good &= counts == [1, 1, 1, 1]
    mark("the clip", good, f"logit bound {want:.5f}, counts {counts}")


def mcc_ties(rng):
    s = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32).astype(np.float64)
    y = np.array([False, True, False, True])
    t = C.mcc_threshold(s, y)
    good = t == float(np.float32(0.2)) and C.mcc_ties(s, y, t)[0] == 2
    tied_cases = 0
    for _ in range(60):
        # small n, because exact ties are rare at larger n
        n = int(rng.integers(4, 13))
        y = rng.random(n) < 0.5
        y[0], y[1] = True, False
        v = np.round(y + rng.normal(size=n)).astype(np.float32).astype(np.float64)
        t = C.mcc_threshold(v, y)
        ties = C.mcc_ties(v, y, t)[0]
        keys = {}
        for c in np.unique(v):
            pred = v >= c
            keys[c] = C.signed_squared_mcc(int((pred & y).sum()), int((pred & ~y).sum()),
                                           int((~pred & ~y).sum()), int((~pred & y).sum()))
        best = max(keys.values())
        brute = [c for c, k in keys.items() if k == best]
        good &= t == min(brute) and ties == len(brute)
        tied_cases += ties > 1
    mark("MCC ties go to the lowest threshold", good and tied_cases > 0, f"{tied_cases} of 60 with a tie")


def band_hand_case():
    p = np.array([0.125, 0.25, 0.375, 0.5, 0.625])
    # distances 0.25, 0.125, 0, 0.125, 0.25
    p_t = 0.375
    want = {0: (-np.inf, 0, 0), 1: (0.0, 1, 1), 2: (0.125, 3, 2), 3: (0.125, 3, 2), 4: (0.25, 5, 2), 5: (0.25, 5, 2)}
    got = {}
    for k in want:
        w = C.band_width(p, p_t, k)
        got[k] = (w, *C.band_counts(p, p_t, w))
    mark("band, hand case", got == want, "" if got == want else f"{got}")


def band_brute_force(rng):
    good, overshoots = True, 0
    for _ in range(60):
        n = int(rng.integers(100, 500))
        s, y = synth(rng, n, 1, prevalence=0.2, decimals=2)
        s = np.clip(s, 0.01, 0.99)
        count = int(rng.integers(0, n + 1))
        rule = C.probability_fit(s, y, ("a",), [count])
        p = C.platt_map(rule.a[0], rule.b[0], s[:, 0].astype(np.float64))
        d = np.abs(p - rule.p_t[0])
        if count == 0:
            w_brute, k_brute = -np.inf, 0
        else:
            options = [(float(c), int((d <= c).sum())) for c in np.unique(d)]
            w_brute, k_brute = min((o for o in options if o[1] >= count), key=lambda o: o[0])
        flagged = conformal.flagged(C.probability_apply(rule, s))[:, 0].sum()
        good &= rule.w[0] == w_brute and rule.n_flagged[0] == k_brute
        good &= int(flagged) == k_brute and k_brute >= count
        overshoots += k_brute > count
    mark("band, brute force on forced ties", good and overshoots > 0, f"{overshoots} of 60 overshoot")
    s, y = synth(rng, 300, 1, prevalence=0.2)
    empty = C.probability_fit(s, y, ("a",), [0])
    sets = C.probability_apply(empty, s)[:, 0]
    want = np.where(s[:, 0].astype(np.float64) >= empty.t_raw[0], conformal.YES, conformal.NO)
    good = np.array_equal(sets, want) and empty.n_flagged[0] == 0 and np.isinf(empty.w[0])
    every = C.probability_fit(s, y, ("a",), [300])
    good &= bool(conformal.flagged(C.probability_apply(every, s)).all()) and every.n_flagged[0] == 300
    mark("band edge values", good)


def main():
    rng = np.random.default_rng(20261030)
    round_trips(rng)
    marginal_rank(rng)
    marginal_coverage(rng)
    pooled_quantile(rng)
    platt(rng)
    clip()
    mcc_ties(rng)
    band_hand_case()
    band_brute_force(rng)
    print(f"{sum(RESULTS)} of {len(RESULTS)} passed")
    # a failed check fails the run
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
