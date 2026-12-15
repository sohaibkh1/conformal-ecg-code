import math
import sys

import numpy as np
from scipy.stats import beta

from src import conformal as c
from src import data

# synthetic scores only; draw n uses default_rng([SEED, n]), so a rerun prints the same numbers
SEED = 20261020
DRAWS = 100_000
N_POS = range(9, 48)
TOL_POS = 0.005
N_NEG = (99, 2099, 2117, 2136)
# about five standard errors at 100,000 draws
TOL_NEG = 0.0016
NEG_CHUNK = 5_000
results = {}


def report(name, ok, detail=""):
    results[name] = ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


def expected_coverage(n, alpha):
    # the same quantity in plain floats, independent of conformal_rank
    return math.ceil((n + 1) * (1 - alpha)) / (n + 1)


def one_rank_low(nonconformity, alpha):
    """A deliberately wrong threshold, the negative control."""
    n = nonconformity.shape[-1]
    k = c.conformal_rank(n, alpha) - 1
    return np.partition(nonconformity, k - 1, axis=-1)[..., k - 1]


def references_agree():
    worst_mean, worst_p5 = 0.0, 0.0
    for n in N_POS:
        k = c.conformal_rank(n, c.ALPHA_POSITIVE)
        low = n + 1 - k
        worst_mean = max(worst_mean, abs(expected_coverage(n, c.ALPHA_POSITIVE) - beta.mean(n + 1 - low, low)))
        worst_p5 = max(worst_p5, abs(beta.ppf(0.05, n + 1 - low, low) - data.fifth_percentile(n)))
    report("ceil formula equals Beta mean, n 9 to 47", worst_mean <= 1e-12, f"max diff {worst_mean:.2e}")
    report("5th percentile equals data.fifth_percentile", worst_p5 <= 1e-12, f"max diff {worst_p5:.2e}")
    report("alpha for positives equals the data module's", c.ALPHA_POSITIVE == data.ALPHA_POSITIVE,
           f"{c.ALPHA_POSITIVE} vs {data.ALPHA_POSITIVE}")


def positive_coverage():
    alpha = c.ALPHA_POSITIVE
    print(f"\npositives, alpha {alpha}, {DRAWS:,} draws per n, seed {SEED}, tolerance {TOL_POS} "
          f"(SE about {math.sqrt(0.9 * 0.1 / DRAWS):.5f})")
    print(f"{'n':>3} {'k':>3} {'l':>2} {'expected':>9} {'coverage':>9} {'diff_pp':>8} {'z':>6} {'broken':>9} {'broken_pp':>9}")
    ok_all, control_caught, worst = True, True, 0.0
    for n in N_POS:
        rng = np.random.default_rng([SEED, n])
        s_cal = rng.beta(5, 2, size=(DRAWS, n))
        s_test = rng.beta(5, 2, size=DRAWS)
        v_cal, v_test = 1.0 - s_cal, 1.0 - s_test
        coverage = np.mean(v_test <= c.conformal_threshold(v_cal, alpha))
        coverage_broken = np.mean(v_test <= one_rank_low(v_cal, alpha))
        expected = expected_coverage(n, alpha)
        se = math.sqrt(expected * (1 - expected) / DRAWS)
        diff, diff_broken = coverage - expected, coverage_broken - expected
        k = c.conformal_rank(n, alpha)
        ok_all &= abs(diff) <= TOL_POS
        control_caught &= abs(diff_broken) > TOL_POS
        worst = max(worst, abs(diff))
        print(f"{n:>3} {k:>3} {n + 1 - k:>2} {expected:>9.5f} {coverage:>9.5f} {100 * diff:>+8.3f} "
              f"{diff / se:>+6.2f} {coverage_broken:>9.5f} {100 * diff_broken:>+9.3f}")
    report("coverage within 0.5 points at every n 9 to 47", ok_all, f"worst |diff| {100 * worst:.3f} pp")
    report("one rank low threshold fails at every n", control_caught)


def negative_coverage():
    alpha = c.ALPHA_NEGATIVE
    print(f"\nnegatives, alpha {alpha}, {DRAWS:,} draws per n in chunks of {NEG_CHUNK:,}, tolerance {TOL_NEG}")
    ok_all = True
    for n in N_NEG:
        rng = np.random.default_rng([SEED, n])
        hits = 0
        for _ in range(DRAWS // NEG_CHUNK):
            s_cal = rng.beta(2, 5, size=(NEG_CHUNK, n))
            s_test = rng.beta(2, 5, size=NEG_CHUNK)
            hits += int(np.sum(s_test <= c.conformal_threshold(s_cal, alpha)))
        coverage = hits / DRAWS
        expected = expected_coverage(n, alpha)
        se = math.sqrt(expected * (1 - expected) / DRAWS)
        ok_all &= abs(coverage - expected) <= TOL_NEG
        print(f"  n {n:>5}  k {c.conformal_rank(n, alpha):>5}  expected {expected:.5f}  coverage {coverage:.5f}  "
              f"diff {100 * (coverage - expected):+.3f} pp  z {(coverage - expected) / se:+.2f}")
    report("negative coverage within 0.16 points", ok_all)


def fit_matches_threshold():
    rng = np.random.default_rng([SEED, 5])
    ok = True
    for _ in range(200):
        n_pos, n_neg = int(rng.integers(9, 61)), int(rng.integers(99, 300))
        s = rng.random(n_pos + n_neg)[:, None]
        y = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)][:, None]
        th = c.fit(s, y, ["x"])
        ok &= th.q_pos[0] == c.conformal_threshold(1.0 - s[:n_pos, 0], c.ALPHA_POSITIVE)
        ok &= th.q_neg[0] == c.conformal_threshold(s[n_pos:, 0], c.ALPHA_NEGATIVE)
        ok &= th.n_pos[0] == n_pos and th.n_neg[0] == n_neg
    report("fit thresholds equal conformal_threshold, 200 cases", bool(ok))


def hand_built(dtype):
    pos_a = np.round(0.2 + 0.1 * np.arange(9), 1)
    pos_b = np.round(0.80 + 0.02 * np.arange(9), 2)
    neg = np.linspace(0.0, 0.5, 100)
    cal = np.c_[np.r_[pos_a, neg], np.r_[pos_b, neg]].astype(dtype)
    lab = np.r_[np.ones(9, int), np.zeros(100, int)]
    th = c.fit(cal, np.c_[lab, lab], ["A", "B"])
    f = lambda v: np.asarray(v, dtype=dtype)
    expected_q = (1.0 - float(f(0.2)), 0.5, 1.0 - float(f(0.8)), 0.5)
    got_q = (th.q_pos[0], th.q_neg[0], th.q_pos[1], th.q_neg[1])
    report(f"thresholds as expected ({np.dtype(dtype).name})", got_q == expected_q,
           f"q_pos A {got_q[0]:.6g}, q_neg A {got_q[1]:.6g}, q_pos B {got_q[2]:.6g}, q_neg B {got_q[3]:.6g}")
    # one unit in the last place either side of B's ties
    below_08, above_05 = np.nextafter(f(0.8), f(0.0)), np.nextafter(f(0.5), f(1.0))
    test = np.array([[0.10, 0.10], [0.35, 0.65], [0.70, 0.90], [0.2, 0.8], [0.5, 0.5], [0.7, below_08],
                     [0.7, above_05]], dtype=dtype)
    expected = np.array([[c.NO, c.NO], [c.BOTH, c.EMPTY], [c.YES, c.YES], [c.BOTH, c.YES], [c.BOTH, c.NO],
                         [c.YES, c.EMPTY], [c.YES, c.EMPTY]])
    got = c.apply(th, test)
    for i in range(len(test)):
        for j, name in enumerate("AB"):
            print(f"    row {i + 1} {name}: s = {float(test[i, j])!r:<22} expected "
                  f"{c.SET_NAMES[expected[i, j]]:<10} got {c.SET_NAMES[int(got[i, j])]:<10} "
                  f"{'ok' if got[i, j] == expected[i, j] else 'MISMATCH'}")
    seen = set(np.unique(got).tolist())
    report(f"all hand built sets as expected ({np.dtype(dtype).name})", bool(np.all(got == expected)))
    report(f"all four sets reached ({np.dtype(dtype).name})", seen == {c.EMPTY, c.YES, c.NO, c.BOTH},
           f"{sorted(c.SET_NAMES[v] for v in seen)}")


def below_floor():
    rng = np.random.default_rng([SEED, 7])
    s = rng.random((8 + 98, 1))
    y = np.r_[np.ones(8, int), np.zeros(98, int)][:, None]
    th = c.fit(s, y, ["x"])
    sets = c.apply(th, rng.random((1000, 1)))
    ok = (np.isinf(th.q_pos[0]) and not th.calibrated_pos[0] and np.isinf(th.q_neg[0])
          and not th.calibrated_neg[0] and np.all(sets == c.BOTH))
    report("8 positives and 98 negatives give no finite threshold and always both labels", bool(ok))


def bad_inputs():
    s = np.full((10, 2), 0.5)
    y = np.zeros((10, 2), int)
    cases = {"labels shape mismatch": lambda: c.fit(s, y[:, :1], ["A", "B"]),
             "labels not 0 or 1": lambda: c.fit(s, y + 2, ["A", "B"]),
             "too many statement names": lambda: c.fit(s, y, ["A", "B", "C"]),
             "too few statement names": lambda: c.fit(s, y, ["A"]),
             "NaN score": lambda: c.fit(np.where(np.eye(10, 2) == 1, np.nan, s), y, ["A", "B"])}
    ok = True
    for name, call in cases.items():
        try:
            call()
            print(f"    {name}: no error")
            ok = False
        except (ValueError, TypeError) as e:
            print(f"    {name}: raised {type(e).__name__}: {e}")
    report("bad inputs raise", ok)


def main():
    print(f"conformal layer validation, seed {SEED}, numpy {np.__version__}\n")
    references_agree()
    positive_coverage()
    negative_coverage()
    print()
    fit_matches_threshold()
    print("\nhand built cases")
    hand_built(np.float64)
    hand_built(np.float32)
    print()
    below_floor()
    print("\nbad inputs")
    bad_inputs()
    failed = sum(not v for v in results.values())
    print(f"\n{len(results) - failed} of {len(results)} checks passed")
    # a failed check fails the run
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
