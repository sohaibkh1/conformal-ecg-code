import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import conformal, data, evaluate, posthoc

PAIRS = (("male", "female"), ("60 to 74", "under 60"), ("75 and over", "under 60"), ("75 and over", "60 to 74"))
FIELDS = ("coverage", "coverage_yes", "records_flagged")


def interval(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--data-dir", required=True, help="PTB-XL download, for each record's sex and age")
    args = parser.parse_args()
    results = Path(args.results)

    layer = conformal.load_thresholds(results / "layer.npz")
    marginal = conformal.load_thresholds(results / "marginal.npz")
    names = list(layer.statements)
    s10, y10, patient10, ecg10 = evaluate.load_scores(results / "fold10_scores.npz", names)
    db = pd.read_csv(data.find_release(args.data_dir) / "ptbxl_database.csv",
                     usecols=["ecg_id", "age", "sex"]).set_index("ecg_id")
    meta = db.loc[ecg10]
    groups = posthoc.age_sex_groups(meta["sex"].to_numpy(), meta["age"].to_numpy())
    everyone = {"all": np.ones(len(ecg10), bool), **groups}
    rules = {"layer": conformal.apply(layer, s10), "marginal": conformal.apply(marginal, s10)}
    patients = np.asarray(patient10)

    table = {}
    for rule, sets in rules.items():
        table[rule] = {}
        for name, g in everyone.items():
            row = posthoc.group_row(sets, y10, g)
            row["patients"] = int(len(np.unique(patients[g])))
            table[rule][name] = row

    # paired patient bootstrap: a patient's records stay together whatever group they fall in
    draws = posthoc.resample_rows(rules, y10, patient10)
    boot = {rule: {name: [posthoc.group_row(sets[r], y10[r], g[r]) for r in draws] for name, g in everyone.items()}
            for rule, sets in rules.items()}
    for rule in rules:
        for name in everyone:
            for f in FIELDS:
                table[rule][name][f + "_interval"] = interval([b[f] for b in boot[rule][name]])
    differences = {rule: {f"{a} minus {b}": {f: [table[rule][a][f] - table[rule][b][f],
                                                 *interval([x[f] - z[f] for x, z in zip(boot[rule][a], boot[rule][b])])]
                                             for f in FIELDS}
                          for a, b in PAIRS}
                   for rule in rules}

    # where the positives answered no fall, against what each group's mix of diagnoses would predict
    misses = {}
    for rule, sets in rules.items():
        miss = (sets == conformal.NO) & y10
        rate = miss.sum(0) / y10.sum(0)
        share = y10.sum(0) / y10.sum()
        total_no, total_positives = int(miss.sum()), int(y10.sum())
        misses[rule] = {name: {"answered_no": int(miss[g].sum()),
                               "expected_by_share": total_no * int(y10[g].sum()) / total_positives,
                               "expected_by_mix": float((y10[g].sum(0) * rate).sum()),
                               "coverage_at_overall_mix": float((share * (1 - miss[g].sum(0) / y10[g].sum(0))).sum())}
                        for name, g in groups.items()}
    per_statement = [{"statement": name, **{g_name: {"positives": int(y10[g, j].sum()),
                                                     "answered_no": int(((rules["layer"][g, j] == conformal.NO)
                                                                         & y10[g, j]).sum())}
                                            for g_name, g in groups.items()}}
                     for j, name in enumerate(names)]

    out = {"seed": evaluate.BOOTSTRAP_SEED, "resamples": len(draws), "age_cuts": list(posthoc.AGE_CUTS),
           "table": table, "differences": differences, "misses": misses, "per_statement": per_statement}
    (results / "groups.json").write_text(json.dumps(out, indent=1))
    for name in everyone:
        r = table["layer"][name]
        low, high = r["coverage_interval"]
        print(f"{name:12s} {r['positives']:4d} positives  coverage {r['coverage']:.4f} [{low:.4f}, {high:.4f}]  "
              f"answered no {r['positives_no']:3d}  records sent to a person {r['records_flagged']:.4f}")
    d = differences["layer"]["75 and over minus under 60"]["coverage"]
    print(f"75 and over minus under 60: {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]")


if __name__ == "__main__":
    main()
