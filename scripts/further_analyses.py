import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import compare, comparators, conformal, evaluate, georgia

LEAVE_OUT = ("LPFB", "ISCAS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)

    layer = conformal.load_thresholds(results / "layer.npz")
    rule = comparators.load_rule(results / "probability_rule.npz")
    names = list(layer.statements)
    s9, y9, _, _ = evaluate.load_scores(results / "fold9_scores.npz", names)
    s10, y10, patient10, _ = evaluate.load_scores(results / "fold10_scores.npz", names)
    fold10 = json.loads((results / "fold10_results.json").read_text())
    out = {}

    # where the layer's sets lie on the score scale
    out["score_band"] = conformal.score_band(layer)

    # how fold 10 positives are split between the sets, and how often an automated yes is right
    sets = conformal.apply(layer, s10)
    split = evaluate.set_split(sets, y10)
    stats_layer, _ = evaluate.rule_stats(sets, y10)
    stats_probability, _ = evaluate.rule_stats(comparators.probability_apply(rule, s10), y10)
    missed_probability, _ = evaluate.misses(stats_probability["coverage_yes"], y9.sum(0))
    out["set_split"] = {k: np.asarray(v).tolist() for k, v in split.items()}
    out["set_split_macro"] = {k: float(np.nanmean(split[k])) for k in ("yes", "both", "no", "empty", "yes_precision")}
    out["selective_risk_macro"] = {"layer": float(stats_layer["selective_risk"].mean()),
                                   "probability": float(stats_probability["selective_risk"].mean())}
    out["mean_prevalence"] = float(y10.mean(0).mean())
    out["probability_rule_misses"] = int(missed_probability.sum())
    out["flagged_share"] = {"all": evaluate.flagged_share(sets, names),
                            "without_" + "_".join(LEAVE_OUT): evaluate.flagged_share(sets, names, LEAVE_OUT)}

    # the frozen model's discrimination, resampling patients on fold 10 and records on Georgia
    out["discrimination_fold10"] = evaluate.discrimination(s10, y10, patient10, evaluate.DISCRIMINATION_SEED_FOLD10)
    with np.load(results / "georgia_scores.npz") as z:
        records, scores = [str(r) for r in z["record"]], z["scores"]
    with np.load(results / "fold9_scores.npz") as z:
        columns = [list(z["statements"]).index(n) for n in names]
    labels = pd.read_csv(results / "georgia_labels.csv").set_index("record")
    six = [names.index(s) for s in georgia.STATEMENTS]
    y_georgia = np.ascontiguousarray(labels.loc[records, list(georgia.STATEMENTS)].to_numpy().astype(bool))
    out["discrimination_georgia"] = evaluate.discrimination(scores[:, columns].astype(np.float64)[:, six], y_georgia,
                                                            np.arange(len(records)), evaluate.DISCRIMINATION_SEED_GEORGIA)

    # how often H2's count clause could pass at each true coverage
    n9 = [r["positives_fold9"] for r in fold10["statements"]]
    n10 = [r["positives_fold10"] for r in fold10["statements"]]
    out["count_test_power"] = evaluate.count_test_power(n9, n10)

    # macro MCC as the mean of per split values, beside the pooled figure
    arm_results = json.loads((results / "arm_comparison.json").read_text())
    out["per_split_mcc"] = compare.per_split_mcc(results / "arms", arm_results["mcc"]["arms"])

    (results / "further_analyses.json").write_text(json.dumps(out, indent=1, default=float))
    print("score band on", sum(r["is_band"] for r in out["score_band"]), "of", len(names), "statements")
    print("fold 10 positives, macro shares:", {k: round(v, 4) for k, v in out["set_split_macro"].items()})
    print("flagged for at least one statement:", {k: round(v, 4) for k, v in out["flagged_share"].items()})
    for where in ("fold10", "georgia"):
        d = out[f"discrimination_{where}"]
        print(f"{where}: macro AUROC {d['auroc']:.4f} [{d['auroc_interval'][0]:.4f}, {d['auroc_interval'][1]:.4f}], "
              f"PR-AUC {d['pr_auc']:.4f} [{d['pr_auc_interval'][0]:.4f}, {d['pr_auc_interval'][1]:.4f}]")
    for c in ("0.90", "0.85", "0.80"):
        print(f"count clause passes at true coverage {c}: {out['count_test_power'][c]['pass']:.3f}")
    print("per split macro MCC:", {a: round(v["mean_of_splits"], 5) for a, v in out["per_split_mcc"].items()})


if __name__ == "__main__":
    main()
