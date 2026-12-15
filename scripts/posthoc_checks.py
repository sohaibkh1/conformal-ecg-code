import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstest

from src import compare, conformal, data, evaluate, georgia, posthoc

# the two statements whose positive thresholds sit on a calibration score near zero
NEAR_ZERO = ("LPFB", "ISCAS")
# the patient bootstrap of fold 10 that describe.py uses; a draw with no positive among the six is skipped
SIX_SEED = 20261117
SIX_RESAMPLES = 1000
MCC_PAIR = ("unweighted", "oversampling")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--data-dir", required=True, help="PTB-XL download")
    args = parser.parse_args()
    results = Path(args.results)

    layer = conformal.load_thresholds(results / "layer.npz")
    names = list(layer.statements)
    s9, y9, _, _ = evaluate.load_scores(results / "fold9_scores.npz", names)
    s10, y10, patient10, ecg10 = evaluate.load_scores(results / "fold10_scores.npz", names)
    sets9, sets10 = conformal.apply(layer, s9), conformal.apply(layer, s10)
    out = {}

    # fold 10's positives ranked among fold 9's, which are uniform if the two folds are exchangeable
    u = posthoc.rank_fractions(s9, y9, s10, y10)
    out["exchangeability"] = {"positives": len(u), "mean_rank_fraction": float(u.mean()),
                              "share_below_0.1": float((u < 0.1).mean()), "ks_p": float(kstest(u, "uniform").pvalue)}

    # on fold 9, in sample: the automatic yes answers, and the abstention had each threshold set by a single
    # positive been set by the next one up
    report = json.loads((results / "calibration_report.json").read_text(encoding="utf-8"))
    single = [r["rank"] == r["n_pos"] for r in report["lowest_positives"]]
    before = conformal.flagged(sets9).mean(0)
    after = posthoc.abstention_without_lowest(layer, s9, y9, single)
    yes = sets9 == conformal.YES
    out["fold9"] = {
        "automatic_yes": int(yes.sum()), "automatic_yes_right": int((yes & y9).sum()),
        "share_right": float((yes & y9).sum() / yes.sum()),
        "single_positive": {names[j]: {"abstention": float(before[j]), "without_lowest": float(after[j])}
                            for j in range(len(names)) if single[j]},
        "mean_abstention": [float(before.mean()), float(after.mean())]}

    # the rank correlation of abstention with PR-AUC on fold 10, with and without the two near zero statements
    fold10 = json.loads((results / "fold10_results.json").read_text(encoding="utf-8"))
    abstention = np.array([r["layer.abstention"][0] for r in fold10["statements"]])
    pr_auc = np.array([r["model.pr_auc"][0] for r in fold10["statements"]])
    keep = [j for j, n in enumerate(names) if n not in NEAR_ZERO]
    out["rho"] = {"all": evaluate.spearman_rho(abstention, pr_auc),
                  "without": evaluate.spearman_rho(abstention[keep], pr_auc[keep]), "left_out": list(NEAR_ZERO)}
    # the share of fold 10 records the two flag on their own
    near_zero = [names.index(n) for n in NEAR_ZERO]
    out["near_zero_flagged"] = float(conformal.flagged(sets10)[:, near_zero].any(axis=1).mean())

    # fold 10's positives, and those the layer answered no, by the likelihood PTB-XL lists with each label
    records, statements = data.load_metadata(args.data_dir)
    kept = data.keep_diagnostic(records, statements)
    missed = np.argwhere((sets10 == conformal.NO) & y10)
    listed = [kept.scp_codes[int(ecg10[i])][names[j]] for i, j in missed]
    out["fold10_likelihood"] = {**data.low_likelihood(kept[kept.strat_fold == data.TEST_FOLD], names),
                                "missed": len(listed),
                                "missed_listed_low": sum(v in data.LOW_LIKELIHOOD for v in listed)}

    # Georgia records whose 44 scores repeat another's exactly, and the layer's coverage over the six with one
    # record kept from each group
    with np.load(results / "georgia_scores.npz") as z:
        scores_g, records_g = z["scores"], [str(r) for r in z["record"]]
    labels = pd.read_csv(results / "georgia_labels.csv").set_index("record")
    six = [names.index(n) for n in georgia.STATEMENTS]
    y_g = labels.loc[records_g, list(georgia.STATEMENTS)].to_numpy().astype(bool)
    with np.load(results / "fold10_scores.npz") as z:
        columns = [list(z["statements"]).index(n) for n in names]
    sets_g = conformal.apply(layer, scores_g[:, columns].astype(np.float64))[:, six]
    group, size = posthoc.identical_rows(scores_g)
    repeated = np.flatnonzero(size > 1)
    first = np.zeros(len(group), bool)
    first[np.unique(group, return_index=True)[1]] = True
    out["georgia_repeated_scores"] = {
        "records": len(group), "distinct": len(size), "groups": len(repeated),
        "pairs": int((size[repeated] == 2).sum()), "triples": int((size[repeated] == 3).sum()),
        "records_in_groups": int(size[repeated].sum()), "surplus": len(group) - len(size),
        "surplus_share": (len(group) - len(size)) / len(group),
        "labels_agree": sum(len({tuple(y_g[i]) for i in np.flatnonzero(group == g)}) == 1 for g in repeated),
        "coverage_six": {"all": float(posthoc.macro(sets_g, y_g)[0]),
                         "one_per_group": float(posthoc.macro(sets_g[first], y_g[first])[0])}}

    # the conversion alone on fold 10: the same records scored from the 100 Hz files and from the converted
    # 500 Hz files, paired on the same patient draws as describe.py
    with np.load(results / "scores500.npz") as z:
        row = {int(e): i for i, e in enumerate(z["ecg_id"])}
        s500 = z["scores"][[row[int(e)] for e in ecg10]][:, columns].astype(np.float64)
    sets500 = conformal.apply(layer, s500)
    order, starts, counts = evaluate.patient_rows(patient10)
    rng = np.random.default_rng(SIX_SEED)
    draws = [evaluate.rows_of(rng.integers(0, len(counts), size=len(counts)), order, starts, counts)
             for _ in range(SIX_RESAMPLES)]
    draws = [r for r in draws if y10[r][:, six].sum(0).min() > 0]
    out["conversion_fold10"] = {
        "sets_changed": int((sets500 != sets10).sum()), "pairs": int(sets10.size),
        "six": {"coverage_100hz": float(posthoc.macro(sets10[:, six], y10[:, six])[0]),
                "coverage_500hz": float(posthoc.macro(sets500[:, six], y10[:, six])[0]),
                **posthoc.paired(sets500[:, six], sets10[:, six], y10[:, six], draws)},
        "seed": SIX_SEED, "resamples": len(draws)}

    # the margin by which the selection's two arms differ in macro MCC under the other readings of its details
    oof = results / "arms"
    placements = compare.cut_placements(oof, MCC_PAIR)
    splits = compare.per_split_mcc(oof, MCC_PAIR)
    a, b = MCC_PAIR
    out["mcc_margins"] = {
        "placements": placements,
        "margin": {p: placements[a][p] - placements[b][p] for p in compare.CUT_PLACEMENTS},
        "mean_of_splits": splits[a]["mean_of_splits"] - splits[b]["mean_of_splits"]}

    (results / "posthoc_checks.json").write_text(json.dumps(out, indent=1))

    e, f9, rho = out["exchangeability"], out["fold9"], out["rho"]
    print(f"fold 10 positives among fold 9's: mean rank fraction {e['mean_rank_fraction']:.4f}, "
          f"Kolmogorov-Smirnov p {e['ks_p']:.3f}")
    print(f"fold 9 automatic yes: {f9['automatic_yes_right']} right of {f9['automatic_yes']} "
          f"({f9['share_right']:.1%})")
    for name, v in f9["single_positive"].items():
        print(f"  {name:8s} abstention {v['abstention']:.4f}, without its lowest positive {v['without_lowest']:.4f}")
    print(f"rho {rho['all']:.4f}; without {' and '.join(NEAR_ZERO)} {rho['without']:.4f}")
    lk = out["fold10_likelihood"]
    print(f"fold 10 positives listed at 50 or below: {lk['listed_low']} of {lk['positives']}; "
          f"of those answered no: {lk['missed_listed_low']} of {lk['missed']}")
    g = out["georgia_repeated_scores"]
    print(f"Georgia: {g['groups']} groups of identical scores, {g['surplus']} surplus records "
          f"({g['surplus_share']:.2%}); coverage over the six {g['coverage_six']['all']:.4f}, "
          f"one per group {g['coverage_six']['one_per_group']:.4f}")
    c = out["conversion_fold10"]["six"]["coverage"]
    print(f"conversion alone on fold 10, coverage over the six: {c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}]")
    m = out["mcc_margins"]
    print("MCC margins: " + ", ".join(f"{p} {v:.5f}" for p, v in m["margin"].items())
          + f", mean of splits {m['mean_of_splits']:.5f}")


if __name__ == "__main__":
    main()
