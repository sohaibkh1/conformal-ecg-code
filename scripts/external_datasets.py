import argparse

import pandas as pd

from src import data, external

N_GEORGIA = 10344


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="PTB-XL download")
    parser.add_argument("--georgia-dir", help="Georgia download; omit to use the Challenge table only")
    args = parser.parse_args()
    pd.set_option("display.width", 140)

    records, statements = data.load_metadata(args.data_dir)
    kept = data.keep_diagnostic(records, statements)
    targets = data.select_targets(data.label_matrix(kept, statements), kept.strat_fold)
    totals = {name: total for name, total, _, _ in targets}
    table = external.challenge_table()

    mapping = external.corroborate([(name, total) for name, total, _, _ in targets], table)
    print(mapping.to_string(index=False))
    counts, usable = external.screen(mapping, table)
    print()
    print(counts.to_string())
    for candidate, names in usable.items():
        print(f"{candidate}: {len(names)} statements with at least {external.MIN_POSITIVES} positives {names}")

    in_georgia = usable["Georgia"]
    shift = external.prevalence_shift(totals, table, len(kept), N_GEORGIA, in_georgia)
    print()
    print(shift.round(2).to_string(index=False))

    if args.georgia_dir:
        facts = external.georgia_header_facts(args.georgia_dir, table)
        print()
        for key in ("records", "kept", "lengths", "sample_rates", "n_signals", "records_with_other_lead_order",
                    "possible_patient_keys"):
            print(f"{key:30s} {facts[key]}")
        print(facts["positives"].to_string(index=False))


if __name__ == "__main__":
    main()
