import math
import sys
from fractions import Fraction

import numpy as np
import pandas as pd

from src import conformal, data, evaluate, resample

# each test_ function runs under pytest or through main() below


def test_rank_matches_ceiling():
    # ceil((n + 1)(1 - alpha)), worked out in exact fractions apart from conformal_rank
    for alpha in ("0.01", "0.1", "0.4"):
        a = Fraction(alpha)
        for n in range(0, 501):
            assert conformal.conformal_rank(n, float(alpha)) == math.ceil((n + 1) * (1 - a)), (n, alpha)


def test_threshold_is_kth_smallest():
    rng = np.random.default_rng(1)
    for n in (9, 10, 19, 47):
        x = rng.random(n)
        k = math.ceil((n + 1) * 0.9)
        assert conformal.conformal_threshold(x, 0.1) == np.sort(x)[k - 1]
    # five scores are too few for 90%: no finite threshold
    assert np.isinf(conformal.conformal_threshold(rng.random(5), 0.1))


def test_set_codes():
    names = ("A",)
    # yes when 1 - score <= 0.25, no when score <= 0.125; a score on a threshold is inside the set
    # (values exact in binary, so the boundary cases are exact)
    t = conformal.Thresholds(names, np.array([0.25]), np.array([0.125]), None, None, None, None, 0.1, 0.1)
    codes = conformal.apply(t, np.array([[0.75], [0.125], [0.5]], dtype=np.float64))
    assert codes[:, 0].tolist() == [1, 2, 0], codes[:, 0].tolist()
    # thresholds that overlap give both answers
    t = conformal.Thresholds(names, np.array([0.75]), np.array([0.5]), None, None, None, None, 0.1, 0.1)
    assert conformal.apply(t, np.array([[0.375]], dtype=np.float64))[0, 0] == 3


def test_target_rule():
    folds = np.array([9] * 9 + [10] * 9 + [1] * 600)
    labels = pd.DataFrame({
        # 9 in fold 9 and 9 in fold 10: chosen
        "A": np.r_[np.ones(18), np.zeros(600)],
        # 8 in fold 9: too few to calibrate
        "B": np.r_[np.ones(8), np.zeros(1), np.ones(9), np.zeros(600)],
        # 618 records: not rare
        "C": np.ones(618),
        # 9 in fold 9 but 8 in fold 10
        "D": np.r_[np.ones(17), np.zeros(1), np.zeros(600)],
        # chosen, and more records than A
        "E": np.r_[np.ones(18), np.ones(20), np.zeros(580)],
    }).astype(int)
    chosen = data.select_targets(labels, folds)
    assert [row[0] for row in chosen] == ["E", "A"]
    assert chosen[0] == ("E", 38, 9, 9)


def test_patient_draw():
    # records 0, 2 and 5 belong to patient 5; 1 and 4 to patient 3; 3 to patient 7
    order, starts, counts = evaluate.patient_rows(np.array([5, 3, 5, 7, 3, 5]))
    # patients are numbered in sorted order (3, 5, 7); draw 5, 3 and 5 again
    rows = evaluate.rows_of(np.array([1, 0, 1]), order, starts, counts)
    assert rows.tolist() == [0, 2, 5, 1, 4, 0, 2, 5]


def test_header():
    text = ("A0001 2 500 5000\n"
            "A0001.mat 16+24 1000/mV 16 0 28 -1716 0 I\n"
            "A0001.mat 16+24 1000(5)/mV 16 0 7 2029 0 II\n"
            "# Age: 74\n"
            "# Dx: 59118001,164889003\n")
    h = resample.parse_header(text)
    assert (h["n_signals"], h["sample_rate"], h["n_samples"]) == (2, 500.0, 5000)
    assert [(s["gain"], s["baseline"], s["units"], s["lead"]) for s in h["signals"]] == [
        ("1000", None, "mV", "I"), ("1000", "5", "mV", "II")]
    assert h["dx"] == ["59118001", "164889003"]
    # a header that promises three signals and gives two is refused
    try:
        resample.parse_header(text.replace("A0001 2 500", "A0001 3 500"))
    except ValueError:
        return
    raise AssertionError("a wrong signal count was accepted")


def main():
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except AssertionError as error:
            failed += 1
            print(f"FAIL  {test.__name__}  {error}")
    print(f"{len(tests) - failed} of {len(tests)} passed")
    # a failed check fails the run
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
