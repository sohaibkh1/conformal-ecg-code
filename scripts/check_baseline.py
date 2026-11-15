import argparse
from pathlib import Path

import numpy as np

from src import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--arch", default="resnet1d_wang")
    args = parser.parse_args()
    results = Path(args.results)

    out = {}
    for name in ("final", "best"):
        with np.load(results / f"baseline_{args.arch}_{name}.npz") as z:
            names = [str(s) for s in z["statements"]]
            labels = z["labels"]
            targets, epoch = [str(s) for s in z["targets"]], int(z["epoch"])
            out[name] = evaluate.baseline_auroc(z["scores"], labels, names, targets)
            print(f"{name}: epoch {epoch}")
    print(f"{'statement':10s} {'positives':>9s} {'final':>8s} {'best':>8s}")
    for j in np.argsort(out["final"][1], kind="stable"):
        print(f"{names[j]:10s} {out['final'][1][j]:9d} {out['final'][0][j]:8.4f} {out['best'][0][j]:8.4f}")
    for key in ("macro_all", "macro_frequent", "macro_targets"):
        print(f"{key:16s} {out['final'][2][key]:.4f} {out['best'][2][key]:.4f}")
    # the final epoch's weights are the headline, as in the benchmark
    print("check:", evaluate.baseline_check(out["final"][2]))


if __name__ == "__main__":
    main()
