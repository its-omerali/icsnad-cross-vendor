"""Tests for the repeated-vector analysis and the threshold rule."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score

from scripts.icsnad.duplicate_analysis import distinct_ap, vector_ids
from scripts.icsnad.run_benchmark import best_f1_threshold


def test_vector_ids_are_shared_across_arrays():
    a = np.array([[1, 2], [3, 4], [1, 2]], dtype=np.float32)
    b = np.array([[3, 4], [5, 6]], dtype=np.float32)
    ia, ib = vector_ids(a, b)
    assert ia[0] == ia[2] and ia[0] != ia[1]
    assert ib[0] == ia[1]
    assert ib[1] not in set(ia.tolist())


def test_distinct_ap_counts_each_vector_and_label_once():
    # vector 0 is carried by 50 attack flows, vector 1 by one attack flow,
    # vector 2 by 50 benign flows
    vid = np.array([0] * 50 + [1] + [2] * 50)
    y = np.array([1] * 51 + [0] * 50)
    s = np.array([0.9] * 50 + [0.1] + [0.5] * 50)
    assert average_precision_score(y, s) > 0.9
    # on distinct vectors one of the two attack vectors is ranked below the benign one
    assert np.isclose(distinct_ap(vid, y, s), average_precision_score([1, 1, 0], [0.9, 0.1, 0.5]))


def test_best_f1_threshold_maximises_validation_f1():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = y * 0.6 + rng.random(500) * 0.6
    thr = best_f1_threshold(s, y)
    best = f1_score(y, (s >= thr).astype(int))
    for t in np.quantile(s, np.linspace(0.05, 0.95, 19)):
        assert f1_score(y, (s >= t).astype(int)) <= best + 1e-12
