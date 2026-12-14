import argparse
import json
from pathlib import Path

from src import compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)
    out = compare.against_reference(results / "arms")
    (results / "arm_differences.json").write_text(json.dumps(out, indent=1))
    for arm, d in out["less_reference"].items():
        for key, v in d.items():
            low, high = v["interval"]
            print(f"{arm:14s} {key:10s} {v['observed']:+.4f} [{low:+.4f}, {high:+.4f}]")


if __name__ == "__main__":
    main()
