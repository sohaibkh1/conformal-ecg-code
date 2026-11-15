import numpy as np
from scipy.special import expit

# how coverage and selective risk move as a band around the threshold flags more records,
# for 10 and 47 positives in 2,146 records and an AUROC near 0.85
N = 2146
SHARES = (0.10, 0.20, 0.30, 0.50)


def main():
    rng = np.random.default_rng(20261030)
    for n_pos in (10, 47):
        runs = []
        for _ in range(2000):
            y = np.zeros(N, bool)
            y[:n_pos] = True
            p = expit(rng.normal(size=N) + 1.47 * y - 3.5)
            t = np.quantile(p, 0.97)
            distance = np.abs(p - t)
            out = []
            for share in SHARES:
                w = np.sort(distance)[int(np.ceil(share * N)) - 1]
                flagged = distance <= w
                yes, no = (p > t) & ~flagged, (p < t) & ~flagged
                coverage = 1 - (no & y).sum() / n_pos
                risk = ((yes & ~y).sum() + (no & y).sum()) / (yes.sum() + no.sum())
                out.append((flagged.mean(), coverage, risk))
            runs.append(out)
        print(f"positives {n_pos}")
        for flagged, coverage, risk in np.mean(runs, axis=0):
            print(f"  flagged {flagged:.3f}  coverage {coverage:.4f}  selective risk {risk:.5f}")
    print(f"one record of {N} = {1 / N:.6f} of the abstention rate")


if __name__ == "__main__":
    main()
