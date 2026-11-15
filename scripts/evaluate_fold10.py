import argparse
import json
from pathlib import Path

import numpy as np

from src import compare, comparators, conformal, evaluate


def interval(v):
    return f"{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)

    layer = conformal.load_thresholds(results / "layer.npz")
    marginal = conformal.load_thresholds(results / "marginal.npz")
    rule = comparators.load_rule(results / "probability_rule.npz")
    names = list(layer.statements)
    s9, y9, patient9, _ = evaluate.load_scores(results / "fold9_scores.npz", names)
    s10, y10, patient10, _ = evaluate.load_scores(results / "fold10_scores.npz", names)

    # the band premise on fold 9, with the unweighted arm's out of fold AUROC as context
    files = compare.load_arm(results / "arms", "unweighted")
    columns, _ = compare.target_columns(files)
    premise = evaluate.band_premise(s9, y9.astype(np.int64), patient9, names, {"files": files, "columns": columns})
    arm_results = json.loads((results / "arm_comparison.json").read_text())
    development = round(arm_results["layer_on_arms"]["pooled"]["unweighted"]["any_flag_share"], 4)
    res = evaluate.evaluate(names, s9, y9, patient9, s10, y10, patient10, layer, marginal, rule,
                            void=premise["void"], development_flagged=development)
    res["band_premise"] = premise
    (results / "fold10_results.json").write_text(json.dumps(res, indent=1, default=float))

    h1, h2, h3, a4 = res["H1"], res["H2"], res["H3"], res["A4"]
    print(f"{res['records']} records, {res['patients']} patients")
    print(f"H1  marginal coverage {interval(h1['marginal_coverage_macro'])}, upper bound under "
          f"{h1['bound']}: {h1['holds']}")
    print(f"    layer coverage {interval(h1['layer_coverage_macro'])}")
    print(f"H2  misses {h2['misses']} (at most {h2['k']}), rho {h2['spearman']['rho']:.4f}, "
          f"p {h2['spearman']['p_t']:.4f}: {h2['holds']}")
    print(f"H3  gain {interval(h3['gain'])}, added risk {interval(h3['added_risk'])}: {h3['holds']}")
    print(f"A4  flagged for at least one statement {interval(a4['flagged_any'])}: {a4['fires']}")


if __name__ == "__main__":
    main()
