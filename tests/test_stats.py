"""Test cho src/stats.py."""
import numpy as np
import pytest

from src.stats import holm, residual_rate, two_level_bootstrap


def _data(seed=0, S=5, C=3, n_def=20, n_clean=80):
    """passed[S, C, N], y[N]. Ảnh lỗi bị PASS ngẫu nhiên khoảng 40%."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n_def, bool), np.zeros(n_clean, bool)]
    passed = ~y | (rng.random((S, C, len(y))) < 0.4)
    return y, passed, rng


def test_holm_hand_values():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_residual_rate_counts_defects_left_in_pass():
    y = np.array([1, 1, 0, 0, 0], bool)
    passed = np.array([1, 1, 1, 1, 0], bool)
    u = np.array([0.9, 0.1, 0.5, 0.2, 0.0])
    assert residual_rate(y, passed, u, budget=0.2) == pytest.approx(0.5)   # chuyển ảnh 0
    assert residual_rate(y, passed, u, budget=0.4) == pytest.approx(0.5)   # thêm ảnh 2, sạch


def test_identical_sides_give_zero_difference_and_p_one():
    y, passed, rng = _data()
    u = rng.random(passed.shape)
    out = two_level_bootstrap(u, u, passed, y, budget=0.1, n_boot=200)
    assert (out["diff"], out["lo"], out["hi"], out["p"]) == (0.0, 0.0, 0.0, 1.0)


def test_oracle_beats_random_ranking():
    y, passed, rng = _data()
    oracle = np.broadcast_to(y.astype(float), passed.shape) + rng.random(passed.shape) * 0.1
    out = two_level_bootstrap(oracle, rng.random(passed.shape), passed, y, budget=0.1, n_boot=300)
    assert out["diff"] < 0 and out["hi"] < 0 and out["p"] < 0.05


def test_resampling_seeds_widens_the_interval_when_seeds_disagree():
    """Bootstrap chỉ theo ảnh bỏ qua dao động giữa các seed."""
    y, passed, rng = _data(S=5)
    a = rng.random(passed.shape)
    b = a.copy()
    b[:2] = np.broadcast_to(y.astype(float), b[:2].shape)  # chỉ 2 seed có b tốt hơn hẳn
    both = two_level_bootstrap(a, b, passed, y, 0.1, n_boot=400, seed=1)
    images_only = two_level_bootstrap(a, b, passed, y, 0.1, n_boot=400, seed=1, resample_seeds=False)
    assert both["hi"] - both["lo"] > images_only["hi"] - images_only["lo"]


def test_bootstrap_keeps_the_defect_clean_ratio():
    y, passed, rng = _data(n_def=7, n_clean=93)
    out = two_level_bootstrap(rng.random(passed.shape), rng.random(passed.shape), passed, y, 0.1,
                              n_boot=50, return_samples=True)
    assert all(int(y[idx].sum()) == 7 for idx in out["image_samples"])
