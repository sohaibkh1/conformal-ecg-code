import hashlib
import itertools
import platform
import struct
import sys

import numpy as np
import optuna

from src import arms

# what sharing the sampler seed across arms does to the four searches, on stand in objectives
optuna.logging.set_verbosity(optuna.logging.WARNING)
SPLITS, N, REPEATS = (1, 2, 3, 4), 20, 20


def stand_in(arm, p):
    """A fixed objective that differs by arm, in place of a training run."""
    v = -(np.log10(p["max_lr"]) + 2.0) ** 2 - (np.log10(p["weight_decay"]) + 2.0) ** 2
    v -= (p["dropout"] - 0.4) ** 2
    v += {"unweighted": 0.0, "class_weights": -0.01 * p.get("c_k", 0),
          "focal": -0.02 * p.get("gamma", 0.0), "oversampling": 0.03 * p.get("r", 0.0)}[arm]
    return float(v)


def arm_scale(arm, p):
    return {"unweighted": 0.0, "class_weights": p.get("c_k", 0) / arms.C_K_MAX,
            "focal": p.get("gamma", 0.0) / arms.GAMMA_MAX, "oversampling": p.get("r", 0.0)}[arm]


def objective(kind, arm, split, n, p, repeat=0):
    if kind == "weak":
        return stand_in(arm, p)
    if kind == "strong":
        # the optimum moves with the arm
        i = arms.ARMS.index(arm)
        s = arm_scale(arm, p)
        return float(-(np.log10(p["max_lr"]) - (-2.6 + 0.4 * i + 0.6 * s)) ** 2
                     - (np.log10(p["weight_decay"]) - (-3.5 + 0.5 * i - 0.8 * s)) ** 2
                     - 4 * (p["dropout"] - (0.15 + 0.12 * i + 0.1 * s)) ** 2 - (s - 0.25 * i) ** 2)
    rng = np.random.default_rng([20261021, repeat, arms.ARMS.index(arm), split, n])
    v = stand_in(arm, p) + float(rng.normal(0, 0.05))
    if kind == "offset" and arm == "focal":
        v += 0.10
    return v


def pack(params):
    # a fingerprint of every suggested value; the original runs named dropout ps
    out = b""
    for k, v in params.items():
        k = "ps" if k == "dropout" else k
        out += k.encode() + (struct.pack("<q", v) if isinstance(v, int) else struct.pack("<d", v))
    return out


def run(kind, seeding, repeat=0):
    shared, best, digest = {}, {}, hashlib.sha256()
    for split in SPLITS:
        for ai, arm in enumerate(arms.ARMS):
            study = optuna.create_study(direction="maximize")
            rows = []
            for n in range(N):
                base = 1000 * split + n if seeding == "paired" else 10000 * ai + 1000 * split + n
                study.sampler = optuna.samplers.TPESampler(seed=base + 100000 * repeat)
                trial = study.ask()
                p = arms.suggest(arm)(trial)
                study.tell(trial, objective(kind, arm, split, n, p, repeat))
                rows.append(tuple(p[k] for k in ("max_lr", "weight_decay", "dropout")))
                digest.update(pack(p))
            shared[(split, arm)] = rows
            best[(split, arm)] = study.best_value
    out = {"sha": digest.hexdigest()[:16], "best": best}
    for lo, hi, name in ((0, 10, "0-9"), (10, 20, "10-19")):
        all_four = pairs = 0
        per_split = []
        for split in SPLITS:
            a4 = sum(len({shared[(split, a)][n] for a in arms.ARMS}) == 1 for n in range(lo, hi))
            pairs += sum(shared[(split, a)][n] == shared[(split, b)][n]
                         for n in range(lo, hi) for a, b in itertools.combinations(arms.ARMS, 2))
            all_four += a4
            per_split.append(a4)
        out[name] = (all_four, pairs, per_split)
    return out


def gap_spread(first_repeat):
    gaps = {s: {a: [] for a in arms.ARMS[1:]} for s in ("paired", "unpaired")}
    for seeding in ("paired", "unpaired"):
        for repeat in range(first_repeat, first_repeat + REPEATS):
            r = run("noisy", seeding, repeat)
            for split in SPLITS:
                for arm in arms.ARMS[1:]:
                    gaps[seeding][arm].append(r["best"][(split, arm)] - r["best"][(split, "unweighted")])
    for arm in arms.ARMS[1:]:
        sp, su = np.std(gaps["paired"][arm], ddof=1), np.std(gaps["unpaired"][arm], ddof=1)
        print(f"  {arm:14s} paired SD {sp:.4f}  unpaired SD {su:.4f}  ratio {sp / su:.3f}  "
              f"(means {np.mean(gaps['paired'][arm]):+.4f} / {np.mean(gaps['unpaired'][arm]):+.4f})", flush=True)


def main():
    first_repeat = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    print(f"optuna {optuna.__version__}, numpy {np.__version__}, python {platform.python_version()}\n")
    if first_repeat == 0:
        print("overlap of the shared settings, trials 0 to 9 and 10 to 19 (all four agree / pairs agree)")
        for kind in ("weak", "strong", "noisy", "offset"):
            for seeding in ("paired", "unpaired"):
                r = run(kind, seeding)
                a, b = r["0-9"], r["10-19"]
                gap = np.mean([r["best"][(s, "focal")] - r["best"][(s, "unweighted")] for s in SPLITS])
                print(f"{kind:9s} {seeding:9s} | {a[0]:3d} {a[1]:4d} | {b[0]:3d} {b[1]:4d} {str(b[2]):14s} | "
                      f"focal minus unweighted {gap:+.4f} | {r['sha']}", flush=True)
    # a different first repeat moves every seed and noise stream to unused values
    print(f"\nspread of the best value gap (arm minus unweighted), noisy objective, repeats {first_repeat} "
          f"to {first_repeat + REPEATS - 1}")
    gap_spread(first_repeat)


if __name__ == "__main__":
    main()
