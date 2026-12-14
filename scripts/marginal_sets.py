import argparse
import json
from pathlib import Path

import numpy as np

from src import comparators, conformal, evaluate, posthoc

# the marginal rule as frozen (level 0.10) and at level 0.30, the grid point nearest the layer's workload
LEVELS = (0.10, 0.30)


def describe(rule, sets, y, names):
    counts = posthoc.set_counts(sets, y)
    n = y.sum(0)
    empty_share = counts["empty"] / n
    coverage = 1 - counts["no"] / n
    coverage_yes = (counts["yes"] + counts["both"]) / n
    return {"q": rule.q_pos.tolist(),
            "per_statement": [{"statement": name, "positives": int(n[j]),
                               **{k: int(v[j]) for k, v in counts.items()}} for j, name in enumerate(names)],
            "pooled": {k: int(v.sum()) for k, v in counts.items()},
            "positives": int(n.sum()),
            "coverage_macro": float(coverage.mean()), "coverage_yes_macro": float(coverage_yes.mean()),
            "empty_share_macro": float(empty_share.mean()),
            "abstention_macro": float(conformal.flagged(sets).mean(0).mean()),
            "automated_yes": int((sets == conformal.YES).sum()),
            "statements_all_empty": int(((counts["yes"] + counts["both"]) == 0).sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)

    frozen = conformal.load_thresholds(results / "marginal.npz")
    names = list(frozen.statements)
    s9, y9, _, _ = evaluate.load_scores(results / "fold9_scores.npz", names)
    s10, y10, _, _ = evaluate.load_scores(results / "fold10_scores.npz", names)
    out = {}
    for level in LEVELS:
        rule = frozen if level == frozen.alpha_pos else comparators.marginal_fit(s9, y9, names, alpha=level)
        out[f"{level:.2f}"] = describe(rule, conformal.apply(rule, s10), y10, names)
    (results / "marginal_sets.json").write_text(json.dumps(out, indent=1))
    for level, r in out.items():
        p = r["pooled"]
        print(f"marginal rule at level {level}: {r['positives']} rare positives; empty {p['empty']}, yes {p['yes']}, "
              f"no {p['no']}, both {p['both']}; macro coverage {r['coverage_macro']:.4f}, by yes "
              f"{r['coverage_yes_macro']:.4f}, empty share {r['empty_share_macro']:.4f}")


if __name__ == "__main__":
    main()
