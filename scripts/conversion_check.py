import argparse
import json
from pathlib import Path

import numpy as np

from src import conformal, evaluate, georgia, resample

CONTROL_FACTOR = 10.0


def record_path(root, ecg_id):
    return Path(root) / "records500" / f"{ecg_id // 1000 * 1000:05d}" / f"{ecg_id:05d}_hr.hea"


def score_500hz(ptbxl500, ecg_id, s100, results, factor):
    import torch
    from src import model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, mean, sd = model.load_model(results / "model.pt", device)
    arrays, excluded = [], np.zeros(len(ecg_id), bool)
    for i, e in enumerate(ecg_id):
        array, _ = resample.convert(record_path(ptbxl500, int(e)), amplitude_factor=factor)
        if array is None:
            excluded[i] = True
            array = np.zeros((resample.N_SAMPLES_OUT, resample.N_LEADS), np.float32)
        arrays.append(array)
    x = np.stack(arrays)
    scores = model.predict(net, model.standardise(x, np.arange(len(x)), mean, sd, device))
    # records with invalid samples keep their 100 Hz score
    scores[excluded] = s100[excluded]
    return scores, excluded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptbxl500", help="PTB-XL folder holding records500; omit to reuse saved scores")
    parser.add_argument("--control", action="store_true", help="negative control: amplitude times 10, fold 9 only")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)
    tag = "_control" if args.control else ""

    layer = conformal.load_thresholds(results / "layer.npz")
    names = list(layer.statements)
    folds = [9] if args.control else [9, 10]
    parts = [np.load(results / f"fold{fold}_scores.npz") for fold in folds]
    columns = [list(parts[0]["statements"]).index(name) for name in names]
    s100 = np.concatenate([p["scores"] for p in parts])
    y = np.concatenate([p["labels"] for p in parts])[:, columns].astype(bool)
    ecg_id = np.concatenate([p["ecg_id"] for p in parts])
    in_calibration = np.concatenate([np.full(len(p["ecg_id"]), fold == 9) for p, fold in zip(parts, folds)])

    saved = results / f"scores500{tag}.npz"
    if args.ptbxl500:
        factor = CONTROL_FACTOR if args.control else 1.0
        s500, excluded = score_500hz(args.ptbxl500, ecg_id, s100, results, factor)
        np.savez(saved, scores=s500, ecg_id=ecg_id, excluded=excluded)
    with np.load(saved) as z:
        s500, excluded = z["scores"], z["excluded"]
        if not np.array_equal(z["ecg_id"], ecg_id):
            raise ValueError("saved 500 Hz scores are not for these records")

    mapped = [names.index(s) for s in georgia.STATEMENTS]
    res = evaluate.conversion_agreement(layer, s100[:, columns], s500[:, columns], y, in_calibration,
                                        excluded, mapped)
    for pair in res["on_threshold"]:
        pair["ecg_id"] = int(ecg_id[pair["row"]])
    (results / f"conversion_check{tag}.json").write_text(json.dumps(res, indent=1))

    for row in res["changed"]:
        print(f"{row['statement']:8s} sets changed {row['changed']:4d} of {row['kept_pairs']}"
              f"{'' if row['ok'] else '  over 1%'}")
    for row in res["coverage"]:
        print(f"{row['statement']:8s} coverage 100 Hz {row['coverage_100hz']:.4f}, 500 Hz {row['coverage_500hz']:.4f}")
    print(f"macro coverage change {res['macro_coverage_change']:+.6f}; check passes: {res['pass']}")


if __name__ == "__main__":
    main()
