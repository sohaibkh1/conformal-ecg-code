import argparse
import json
from pathlib import Path

import numpy as np

from src import conformal, data, diagnosis, signals
from scripts.conversion_check import record_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--ptbxl", required=True, help="PTB-XL folder holding records100 and records500")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)
    release = data.find_release(args.ptbxl)
    out = {}

    # do the two copies' headers disagree in anything that would explain the mismatch
    out["headers"] = diagnosis.compare_headers(release)
    print(f"headers of {out['headers']['records']} fold 9 records; differing fields {out['headers']['differing']}")

    # which downsampling method reproduces the 100 Hz copy, and the conversion's gain and lag
    cache = signals.load_cache(args.cache_dir)
    rows = signals.fold_rows(cache, [9])
    paths = [record_path(release, int(e)) for e in cache["ecg_id"][rows]]
    out["methods"] = diagnosis.diagnose(np.asarray(cache["signals"][rows]), paths)
    for c in out["methods"]["candidates"]:
        print(f"{c['id']} {c['family']:17s} interior within one step "
              f"{c['within1']['interior'] / c['total']['interior']:.3%}  {'pass' if c['pass'] else ''}")
    print(out["methods"]["filter_reading"])
    print("gain", [round(g, 5) for g in out["methods"]["gain_lag"]["gain"]])
    print("lag ", [round(v, 4) for v in out["methods"]["gain_lag"]["lag"]])

    # how the layer's sets moved in the conversion check
    layer = conformal.load_thresholds(results / "layer.npz")
    names = list(layer.statements)
    parts = [np.load(results / f"fold{f}_scores.npz") for f in (9, 10)]
    columns = [list(parts[0]["statements"]).index(n) for n in names]
    s100 = np.concatenate([p["scores"] for p in parts])[:, columns]
    fold = np.concatenate([np.full(len(p["ecg_id"]), f) for p, f in zip(parts, (9, 10))])
    with np.load(results / "scores500.npz") as z:
        s500, excluded = z["scores"][:, columns], z["excluded"]
    out["set_changes"] = diagnosis.describe_changes(layer, s100, s500, excluded, fold, names)
    print("sets changed:", sum(r["changed"] for r in out["set_changes"]))
    (results / "conversion_diagnosis.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
