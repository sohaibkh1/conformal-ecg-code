import argparse
import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ALPHA_POSITIVE = 0.10
MIN_POSITIVES = 9
MAX_RECORDS = 500
CALIBRATION_FOLD = 9
TEST_FOLD = 10
# PTB-XL's likelihoods below 80, at which a statement is listed as less than certain
LOW_LIKELIHOOD = (15, 35, 50)


def find_release(data_dir):
    # PhysioNet unpacks the release into a folder of the same name
    root = Path(data_dir).expanduser()
    if (root / "ptbxl_database.csv").is_file():
        return root
    hits = sorted(root.rglob("ptbxl_database.csv"))
    if not hits:
        raise FileNotFoundError(f"no ptbxl_database.csv under {root}")
    return hits[0].parent


def load_metadata(data_dir):
    """Every record, and the names of the diagnostic statements in sorted order."""
    release = find_release(data_dir)
    records = pd.read_csv(release / "ptbxl_database.csv", index_col="ecg_id")
    records["scp_codes"] = records.scp_codes.apply(ast.literal_eval)
    scp = pd.read_csv(release / "scp_statements.csv", index_col=0)
    statements = sorted(scp[scp.diagnostic == 1.0].index)
    return records, statements


def keep_diagnostic(records, statements):
    wanted = set(statements)
    has_one = records.scp_codes.apply(lambda codes: any(k in wanted for k in codes))
    return records[has_one].copy()


def label_matrix(records, statements):
    # any recorded likelihood counts as present, as in the PTB-XL benchmark
    return pd.DataFrame(
        {s: records.scp_codes.apply(lambda codes, s=s: s in codes).astype(int) for s in statements},
        index=records.index,
    )


def select_targets(labels, folds):
    """Rare statements as rows of (name, total, fold 9 positives, fold 10 positives)."""
    folds = np.asarray(folds)
    chosen = []
    for name in labels.columns:
        present = labels[name].to_numpy() == 1
        total = int(present.sum())
        n_cal = int((folds[present] == CALIBRATION_FOLD).sum())
        n_test = int((folds[present] == TEST_FOLD).sum())
        if total <= MAX_RECORDS and n_cal >= MIN_POSITIVES and n_test >= MIN_POSITIVES:
            chosen.append((name, total, n_cal, n_test))
    chosen.sort(key=lambda row: -row[1])
    return chosen


def low_likelihood(records, targets):
    """The targets' positives among these records, and how many PTB-XL lists at a likelihood of 15, 35 or 50."""
    pairs = [codes[s] for codes in records.scp_codes for s in targets if s in codes]
    return {"positives": len(pairs), "listed_low": sum(v in LOW_LIKELIHOOD for v in pairs)}


def fifth_percentile(n_calibration, alpha=ALPHA_POSITIVE):
    """5th percentile of the coverage split conformal gives with n calibration points."""
    if n_calibration < 1:
        return float("nan")
    k = math.floor((n_calibration + 1) * alpha)
    if k < 1:
        return float("nan")
    return float(beta.ppf(0.05, n_calibration + 1 - k, k))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()

    records, statements = load_metadata(args.data_dir)
    kept = keep_diagnostic(records, statements)
    labels = label_matrix(kept, statements)
    print(f"records {len(records)}, kept {len(kept)}, statements {len(statements)}")
    print(f"{'statement':10s} {'total':>6s} {'fold9':>6s} {'fold10':>7s} {'5th pct':>8s}")
    for name, total, n_cal, n_test in select_targets(labels, kept.strat_fold):
        print(f"{name:10s} {total:6d} {n_cal:6d} {n_test:7d} {fifth_percentile(n_cal):8.4f}")


if __name__ == "__main__":
    main()
