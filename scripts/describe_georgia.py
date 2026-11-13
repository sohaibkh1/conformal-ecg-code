import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import comparators, conformal, georgia


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)

    layer = conformal.load_thresholds(results / "layer.npz")
    marginal = conformal.load_thresholds(results / "marginal.npz")
    rule = comparators.load_rule(results / "probability_rule.npz")
    names = list(layer.statements)
    with np.load(results / "fold9_scores.npz") as z:
        columns = [list(z["statements"]).index(name) for name in names]
    with np.load(results / "georgia_scores.npz") as z:
        scores, records = z["scores"][:, columns].astype(np.float64), [str(r) for r in z["record"]]
    labels = pd.read_csv(results / "georgia_labels.csv").set_index("record")
    y = labels.loc[records, list(georgia.STATEMENTS)].to_numpy().astype(bool)

    res = georgia.describe(names, scores, y, layer, marginal, rule)
    # positives among all ten second records, including those left out for invalid samples
    kept = labels[labels.n_samples == 5000]
    left_out = json.loads((results / "georgia_left_out.json").read_text())
    for row in res["per_statement"]:
        row["positives_kept"] = int(kept[row["statement"]].sum())
    res["left_out"] = {
        kind: [{"record": r["record"],
                "positive_for": [s for s in georgia.STATEMENTS if labels.loc[r["record"], s]]}
               for r in left_out[kind]] for kind in ("excluded", "flat")}
    (results / "georgia_results.json").write_text(json.dumps(res, indent=1, default=float))

    print(f"{res['records_scored']} records scored")
    for row in res["per_statement"]:
        layer_row = row["layer"]
        print(f"{row['statement']:8s} positives {row['positives_scored']:5d}  layer coverage "
              f"{layer_row['coverage']:.4f}  abstention {layer_row['abstention']:.4f}")
    for key in ("layer.coverage.macro6", "layer.coverage.macro5", "flagged_any18"):
        v = res["macros_and_shares"][key]
        print(f"{key:24s} {v['value']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}]")


if __name__ == "__main__":
    main()
