import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

from src import conformal, data, evaluate, georgia, model, posthoc

GEORGIA_SIX = ("LAO/LAE", "ISCIN", "LPFB", "ISCLA", "RVH", "LNGQT")
# the review's own patient bootstrap for fold 10's coverage over the six; a draw with no positive is skipped
SIX_SEED = 20261117
SIX_RESAMPLES = 1000
MIN_POSITIVES_SHOWN = 10
# PTB-XL's likelihoods below 80, at which a statement is listed as less than certain
LOW_LIKELIHOOD = (15, 35, 50)
NEGATIVE_LEVEL = 0.01


def macro_auroc(scores, labels, columns=None):
    columns = range(labels.shape[1]) if columns is None else columns
    return float(np.mean([roc_auc_score(labels[:, j], scores[:, j]) for j in columns]))


def describe_data(data_dir, targets):
    records, statements = data.load_metadata(data_dir)
    kept = data.keep_diagnostic(records, statements)
    labels = data.label_matrix(kept, statements)
    counts = labels.sum().sort_values(ascending=False)
    folds = {int(f): {"records": int((kept.strat_fold == f).sum()),
                      "patients": int(kept.patient_id[kept.strat_fold == f].nunique())}
             for f in sorted(kept.strat_fold.unique())}
    training = kept.strat_fold <= 7
    aneur = int(labels["ANEUR"].sum())
    return {"records": len(records), "patients": int(records.patient_id.nunique()),
            "statements": len(pd.read_csv(data.find_release(data_dir) / "scp_statements.csv", index_col=0)),
            "statements_diagnostic": len(statements),
            "kept_records": len(kept), "kept_patients": int(kept.patient_id.nunique()),
            "dropped_records": len(records) - len(kept),
            "largest_statement": [counts.index[0], int(counts.iloc[0])],
            "smallest_statement": [counts.index[-1], int(counts.iloc[-1])],
            "largest_over_smallest": float(counts.iloc[0] / counts.iloc[-1]),
            "aneur_records": aneur, "never_flag_aneur_accuracy": 1 - aneur / len(records),
            "folds": folds, "folds_1_to_7": {"records": int(training.sum()),
                                             "patients": int(kept.patient_id[training].nunique())},
            "georgia_six_positives": {s: int(labels[s].sum()) for s in GEORGIA_SIX},
            "prevalence_targets": {s: float(labels[s].mean()) for s in targets},
            "fold9_positives_low_likelihood": low_likelihood(kept[kept.strat_fold == 9], targets)}


def low_likelihood(records, targets):
    """Fold 9's positives of the 18, and how many PTB-XL lists at a likelihood of 15, 35 or 50."""
    pairs = [codes[s] for codes in records.scp_codes for s in targets if s in codes]
    return {"positives": len(pairs), "listed_low": sum(v in LOW_LIKELIHOOD for v in pairs)}


def exact_interval(k, n, level=0.95):
    tail = (1 - level) / 2
    low = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - tail, k + 1, n - k))
    return [low, high]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--data-dir", required=True, help="PTB-XL download")
    args = parser.parse_args()
    results = Path(args.results)
    layer = conformal.load_thresholds(results / "layer.npz")
    names = list(layer.statements)
    out = {"ptbxl": describe_data(args.data_dir, names)}

    # the networks' sizes at 44 outputs
    out["parameters"] = {arch: model.count_params(model.build_model(arch=arch)) for arch in model.ARCHITECTURES}

    # the benchmark's network trained by this project's code, scored on fold 8, against the benchmark's figure
    baseline = {}
    for run in ("best", "final"):
        with np.load(results / f"baseline_resnet1d_wang_{run}.npz") as z:
            s, y, statements, targets = z["scores"], z["labels"].astype(bool), list(z["statements"]), list(z["targets"])
            shown = [j for j in range(y.shape[1]) if y[:, j].sum() >= MIN_POSITIVES_SHOWN]
            baseline[run] = {"epoch": int(z["epoch"]), "auroc_44": macro_auroc(s, y),
                             f"auroc_{len(shown)}_with_{MIN_POSITIVES_SHOWN}_positives": macro_auroc(s, y, shown),
                             "auroc_18": macro_auroc(s, y, [statements.index(t) for t in targets]),
                             "auroc_per_statement": {n: float(roc_auc_score(y[:, j], s[:, j]))
                                                     for j, n in enumerate(statements)},
                             "positives_per_statement": {n: int(y[:, j].sum()) for j, n in enumerate(statements)}}
    out["baseline_fold8"] = baseline

    # the final model on fold 10 over all 44 statements
    with np.load(results / "fold10_scores.npz") as z:
        out["model_fold10_auroc_44"] = macro_auroc(z["scores"].astype(np.float64), z["labels"].astype(bool))

    # the probability rule's Platt slopes, fitted on fold 9
    with np.load(results / "probability_rule.npz") as z:
        out["platt_slopes"] = {"min": float(z["a"].min()), "max": float(z["a"].max()),
                               "positive": int((z["a"] > 0).sum())}

    # records sent to a person for at least one statement, along the layer's grid on fold 10
    s9, y9, _, _ = evaluate.load_scores(results / "fold9_scores.npz", names)
    s10, y10, patient10, _ = evaluate.load_scores(results / "fold10_scores.npz", names)
    out["layer_grid_records_flagged"] = [
        {"alpha_pos": a, "alpha_neg": b,
         "records_flagged": float(conformal.flagged(conformal.apply(conformal.fit(s9, y9, names, alpha_pos=a, alpha_neg=b),
                                                                     s10)).any(axis=1).mean())}
        for a, b in evaluate.ALPHA_GRID]

    # fold 10's coverage over the six statements Georgia shares, with the review's patient bootstrap
    six = [names.index(n) for n in GEORGIA_SIX]
    sets6, y6 = conformal.apply(layer, s10)[:, six], y10[:, six]
    order, starts, counts = evaluate.patient_rows(patient10)
    rng = np.random.default_rng(SIX_SEED)
    draws = [evaluate.rows_of(rng.integers(0, len(counts), size=len(counts)), order, starts, counts)
             for _ in range(SIX_RESAMPLES)]
    values = np.array([posthoc.macro(sets6[r], y6[r])[0] for r in draws if y6[r].sum(0).min() > 0])
    out["fold10_georgia_six"] = {
        "statements": list(GEORGIA_SIX), "positives": y6.sum(0).tolist(), "coverage": posthoc.macro(sets6, y6)[0],
        "interval": np.percentile(values, [2.5, 97.5]).tolist(), "sd": float(values.std(ddof=1)),
        "skipped": SIX_RESAMPLES - len(values), "seed": SIX_SEED,
        "one_positive_worth": (1 / y6.sum(0) / len(six)).tolist()}

    # H1's coverage gain, the layer less the marginal rule, paired on the evaluation's own resamples
    marginal = conformal.load_thresholds(results / "marginal.npz")
    layer_sets, marginal_sets = conformal.apply(layer, s10), conformal.apply(marginal, s10)
    paired = posthoc.paired(layer_sets, marginal_sets, y10,
                            posthoc.resample_rows({"layer": layer_sets, "marginal": marginal_sets}, y10, patient10))
    out["h1_layer_less_marginal"] = {k: list(v) for k, v in paired.items()}

    # each of the six statements' prevalence in Georgia over its prevalence in PTB-XL's kept records, on every
    # Georgia record read and on those long enough to score
    labels = pd.read_csv(results / "georgia_labels.csv")
    long_enough = labels[labels.n_samples != georgia.SHORT_SAMPLES]
    ptbxl = out["ptbxl"]
    out["prevalence_ratio"] = {
        name: {s: float(part[s].sum() / len(part)) / (ptbxl["georgia_six_positives"][s] / ptbxl["kept_records"])
               for s in GEORGIA_SIX}
        for name, part in (("all_read", labels), ("long_enough", long_enough))}
    out["prevalence_ratio"]["records"] = {"all_read": len(labels), "long_enough": len(long_enough)}

    # patient level coverage on fold 10, pooled over the 18: patient and statement pairs covered
    fold10 = json.loads((results / "fold10_results.json").read_text(encoding="utf-8"))
    out["patient_pairs"] = {}
    for rule in ("layer", "probability", "marginal"):
        rows = [r[f"{rule}.patient"] for r in fold10["statements"]]
        # each statement's patient coverage holds the patients covered, then its interval
        out["patient_pairs"][rule] = {"pairs": sum(r["patients"] for r in rows),
                                      "covered": sum(int(r["coverage"][0]) for r in rows),
                                      "macro": float(np.mean([r["coverage"][0] / r["patients"] for r in rows]))}

    # Georgia's negatives above the frozen negative threshold, which leaves 1% of negatives above it by design
    with np.load(results / "fold9_scores.npz") as z:
        columns = [list(z["statements"]).index(name) for name in names]
    with np.load(results / "georgia_scores.npz") as z:
        g_scores, records = z["scores"][:, columns].astype(np.float64), [str(r) for r in z["record"]]
    six = [names.index(s) for s in GEORGIA_SIX]
    g_sets = conformal.apply(layer, g_scores)[:, six]
    g_labels = labels.set_index("record").loc[records, list(GEORGIA_SIX)].to_numpy().astype(bool)
    above = ~((g_sets == conformal.NO) | (g_sets == conformal.BOTH)) & ~g_labels
    negatives = (~g_labels).sum(0)
    rows = [{"statement": s, "negatives": int(negatives[j]), "above": int(above[:, j].sum()),
             "share": float(above[:, j].sum() / negatives[j]),
             "interval": exact_interval(int(above[:, j].sum()), int(negatives[j]))} for j, s in enumerate(GEORGIA_SIX)]
    out["georgia_negatives_above"] = {"per_statement": rows, "macro": float(np.mean([r["share"] for r in rows])),
                                      "intervals_above_level": sum(r["interval"][0] > NEGATIVE_LEVEL for r in rows)}

    # totals of other outputs that the report quotes
    left_out = json.loads((results / "georgia_left_out.json").read_text(encoding="utf-8"))
    with np.load(results / "georgia_scores.npz") as z:
        scored = len(z["record"])
    out["georgia_records"] = {"read": scored + left_out["short"] + len(left_out["excluded"]), "scored": scored,
                              "short": left_out["short"], "excluded": len(left_out["excluded"])}
    check = json.loads((results / "conversion_check.json").read_text(encoding="utf-8"))
    out["conversion_check_totals"] = {"changed": sum(r["changed"] for r in check["changed"]),
                                      "kept_pairs": sum(r["kept_pairs"] for r in check["changed"])}
    trials = json.loads((results / "arms" / "trials.json").read_text(encoding="utf-8"))
    out["fits"] = {"arm_searches": len(trials["arm_searches"]), "final_search": len(trials["final_search"])}

    (results / "description.json").write_text(json.dumps(out, indent=1))
    p = out["ptbxl"]
    print(f"PTB-XL: {p['records']} records, {p['patients']} patients; kept {p['kept_records']}; folds 1 to 7 "
          f"{p['folds_1_to_7']['records']} records")
    print(f"parameters: {out['parameters']}")
    print(f"baseline on fold 8, macro AUROC over the 44: {baseline['final']['auroc_44']:.4f} (final), "
          f"{baseline['best']['auroc_44']:.4f} (best); model on fold 10: {out['model_fold10_auroc_44']:.4f}")
    g = out["fold10_georgia_six"]
    print(f"fold 10 over the six: {g['coverage']:.4f} [{g['interval'][0]:.4f}, {g['interval'][1]:.4f}]")


if __name__ == "__main__":
    main()
