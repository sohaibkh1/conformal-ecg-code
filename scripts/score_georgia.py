import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src import georgia, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--georgia-dir", required=True)
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    georgia.label_table(args.georgia_dir).to_csv(results / "georgia_labels.csv", index=False, lineterminator="\n")
    # run once, with the model and rules as fitted on PTB-XL
    x, records, left_out = georgia.load_signals(args.georgia_dir)
    net, mean, sd = model.load_model(results / "model.pt", device)
    scores = model.predict(net, model.standardise(x, np.arange(len(x)), mean, sd, device))
    np.savez(results / "georgia_scores.npz", scores=scores, record=np.array(records))
    (results / "georgia_left_out.json").write_text(json.dumps(left_out, indent=1))
    print(f"scored {len(records)} records; {left_out['short']} short, "
          f"{len(left_out['excluded'])} with invalid samples")


if __name__ == "__main__":
    main()
