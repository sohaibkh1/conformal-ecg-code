import numpy as np
from scipy import signal

# how closely downsampling methods agree on 100 synthetic ECGs stored as whole microvolts
METHODS = {
    "poly_kaiser5": lambda x: signal.resample_poly(x, 1, 5, window=("kaiser", 5.0), padtype="line"),
    "poly_hamming": lambda x: signal.resample_poly(x, 1, 5, window="hamming", padtype="line"),
    "poly_default": lambda x: signal.resample_poly(x, 1, 5),
    "fft": lambda x: signal.resample(x, 1000),
    "decimate_iir": lambda x: signal.decimate(x, 5),
    "decimate_fir": lambda x: signal.decimate(x, 5, ftype="fir"),
    "every5th": lambda x: x[::5],
}


def synthetic_ecg(rng, t):
    x = np.zeros(len(t))
    rate = rng.uniform(50, 110) / 60
    for beat in np.arange(rng.uniform(0, 1), 10, 1 / rate):
        x += 1000 * rng.uniform(0.5, 1.5) * np.exp(-((t - beat) / 0.012) ** 2)
        x += 200 * np.exp(-((t - beat - 0.25) / 0.05) ** 2)
        x += 100 * np.exp(-((t - beat + 0.16) / 0.03) ** 2)
    x += 150 * np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 6)) + rng.normal(0, 15, len(t))
    return np.round(x)


def main():
    rng = np.random.default_rng(1)
    t = np.arange(5000) / 500
    records = [synthetic_ecg(rng, t) for _ in range(100)]
    out = {k: np.array([np.round(f(x)) for x in records]) for k, f in METHODS.items()}
    reference = out["poly_kaiser5"]
    for k, v in out.items():
        a = np.abs(v - reference) <= 1
        edges = np.r_[a[:, :20].ravel(), a[:, -20:].ravel()]
        print(f"{k:13s} all {a.mean() * 100:6.2f}%  interior {a[:, 20:-20].mean() * 100:6.2f}%  edges {edges.mean() * 100:6.2f}%")


if __name__ == "__main__":
    main()
