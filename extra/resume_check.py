import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

# a fit killed after its first epoch and run again must end exactly where an uninterrupted fit ends
RUN = """
import sys
sys.path.insert(0, sys.argv[4])
import numpy as np, torch
from src import model, signals, train
cache_dir, run_dir, mode = sys.argv[1:4]
cache = signals.load_cache(cache_dir)
rows = signals.fold_rows(cache, train.TRAIN_FOLDS)
train_rows = np.sort(np.random.default_rng(0).choice(rows, 640, replace=False))
val_rows = signals.fold_rows(cache, [train.SELECTION_FOLD])[:300]
x_train, y_train, x_val, y_val, _, _ = train.development_data(cache, train_rows, val_rows, "cpu")
columns = [c for c in signals.target_columns(cache)[0] if y_val[:, c].sum() > 0]
predict = model.predict
calls = {"n": 0}
def predict_then_stop(net, x, batch=512):
    calls["n"] += 1
    if mode == "kill" and calls["n"] == 2:
        import os
        os._exit(9)
    return predict(net, x, batch)
model.predict = predict_then_stop
result = train.fit(x_train, y_train, x_val, y_val, columns, 0.004, 0.005, 0.35, epochs=3, run_dir=run_dir)
torch.save(result, run_dir + "/result.pt")
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    args = parser.parse_args()
    script = Path(tempfile.mkdtemp()) / "run.py"
    script.write_text(RUN)
    root = Path(__file__).resolve().parent.parent
    run = lambda folder, mode: subprocess.run([sys.executable, str(script), args.cache_dir, folder, mode, str(root)],
                                              cwd=root, capture_output=True, text=True)
    with tempfile.TemporaryDirectory() as straight, tempfile.TemporaryDirectory() as stopped:
        run(straight, "live")
        killed = run(stopped, "kill")
        epoch = torch.load(Path(stopped) / "last.pt", map_location="cpu", weights_only=False)["epoch"]
        run(stopped, "live")
        a = torch.load(Path(straight) / "result.pt", weights_only=False)
        b = torch.load(Path(stopped) / "result.pt", weights_only=False)
    print(f"killed run exit code {killed.returncode}, checkpoint after epoch {epoch}")
    print("history identical:", a["history"] == b["history"])
    print("best and final weights identical:", all(torch.equal(a["state"][k], b["state"][k]) for k in a["state"])
          and all(torch.equal(a["final_state"][k], b["final_state"][k]) for k in a["final_state"]))
    print("best scores identical:", np.array_equal(a["best_scores"], b["best_scores"]))


if __name__ == "__main__":
    main()
