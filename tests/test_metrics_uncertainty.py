"""Test cho src/metrics.py. Các giá trị kỳ vọng đều tính tay được."""
import math

import numpy as np
import pytest
import torch

from src.metrics import (
    augrc,
    aurc,
    auroc,
    average_precision,
    compute_ece,
    compute_selective_metrics,
    get_defect_band_mask,
    metrics_from_histogram,
    pixel_histogram,
    refer_in_pass,
)


# ---------- AURC và AUGRC ----------

@pytest.mark.parametrize(
    "err, expected_aurc, expected_augrc",
    [
        ([0, 0, 0, 1], 0.0625, 0.0625),            # ca sai có confidence thấp nhất
        ([1, 0, 0, 0], (1 + 1/2 + 1/3 + 1/4) / 4, 0.25),  # ca sai có confidence cao nhất
    ],
)
def test_aurc_augrc_hand_values(err, expected_aurc, expected_augrc):
    conf = [4, 3, 2, 1]
    assert aurc(err, conf) == pytest.approx(expected_aurc)
    assert augrc(err, conf) == pytest.approx(expected_augrc)


def test_aurc_ties_do_not_depend_on_input_order():
    assert aurc([1, 0], [5, 5]) == pytest.approx(aurc([0, 1], [5, 5]))
    assert augrc([1, 0], [5, 5]) == pytest.approx(augrc([0, 1], [5, 5]))


# ---------- AUROC và average precision ----------

def test_auroc_hand_values():
    assert auroc([0, 0, 1, 1], [1, 2, 3, 4]) == 1.0
    assert auroc([1, 1, 0, 0], [1, 2, 3, 4]) == 0.0
    assert auroc([0, 1], [7, 7]) == 0.5              # hoà điểm
    assert math.isnan(auroc([0, 0], [1, 2]))         # chỉ có một lớp


def test_average_precision_hand_values():
    assert average_precision([1, 0, 1], [0.9, 0.8, 0.7]) == pytest.approx((1 + 2/3) / 2)
    assert average_precision([1, 0], [0.5, 0.5]) == pytest.approx(0.5)
    assert math.isnan(average_precision([0, 0], [0.1, 0.2]))


# ---------- Chuyển người kiểm trong nhóm PASS ----------

def test_refer_in_pass_picks_most_uncertain_passed_images():
    passed = np.array([1, 1, 1, 0, 0, 1, 1, 0, 1, 1], bool)
    u = np.array([0.1, 0.9, 0.2, 1, 1, 0.3, 0.8, 1, 0, 0.4])
    assert np.flatnonzero(refer_in_pass(passed, u, 0.20)).tolist() == [1, 6]


def test_refer_in_pass_budget_sizes_on_test_set():
    n = 1004
    for budget, expected in [(0.05, 50), (0.10, 100), (0.20, 200)]:
        assert refer_in_pass(np.ones(n, bool), np.arange(n), budget).sum() == expected


def test_refer_in_pass_when_pass_is_smaller_than_budget():
    passed = np.array([0, 0, 1, 0], bool)
    assert refer_in_pass(passed, np.arange(4.0), 0.75).tolist() == [False, False, True, False]
    assert refer_in_pass(np.zeros(4, bool), np.arange(4.0), 0.75).sum() == 0


def test_refer_in_pass_rejects_nan_uncertainty():
    with pytest.raises(ValueError):
        refer_in_pass(np.ones(2, bool), np.array([0.1, np.nan]), 0.5)


def test_margin_ranking_in_pass_equals_score_ranking():
    """Trong nhóm PASS, chuyển theo Margin chính là hạ ngưỡng tau."""
    s = np.random.default_rng(0).random(200)
    tau = 0.6
    passed = s < tau
    by_margin = refer_in_pass(passed, -np.abs(s - tau), 0.10)
    by_score = refer_in_pass(passed, s, 0.10)
    assert np.array_equal(by_margin, by_score)


# ---------- compute_selective_metrics ----------

# 10 ảnh: 4 lỗi (0-3), 6 sạch (4-9). Ảnh 0, 1 bị sót; ảnh 4 bị báo sai.
Y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
PASSED = np.array([1, 1, 0, 0, 0, 1, 1, 1, 1, 1], bool)
U = np.array([0.9, 0.2, 1.0, 1.0, 0.1, 0.8, 0.1, 0.1, 0.1, 0.1])


def test_selective_metrics_hand_values():
    m = compute_selective_metrics(Y, PASSED, U, budgets=(0.10, 0.20, 0.30))
    assert (m["pass_count"], m["fp_count"], m["fn_count"]) == (7, 1, 2)
    assert m["fn_rate_before"] == pytest.approx(0.5)
    assert m["fpr"] == pytest.approx(1 / 6)

    r10, r20, r30 = (m["in_pass"][b] for b in (0.10, 0.20, 0.30))
    assert (r10["referred_count"], r10["residual_fn_count"]) == (1, 1)   # chuyển ảnh 0
    assert r10["residual_fn_rate"] == pytest.approx(0.25)
    assert r10["fn_caught_in_pass_rate"] == pytest.approx(0.5)
    assert r20["residual_fn_count"] == 1                                 # thêm ảnh 5, sạch
    assert r30["residual_fn_count"] == 0                                 # thêm ảnh 1

    # Xếp hạng trên toàn bộ ảnh: 20% ngân sách rơi hết vào hai ảnh lỗi đã bắt đúng.
    a20 = m["all_images"][0.20]
    assert a20["residual_fn_count"] == 2
    assert a20["wasted_on_tp_rate"] == pytest.approx(1.0)


def test_same_pass_group_gives_same_fp_for_any_uncertainty():
    a = compute_selective_metrics(Y, PASSED, U)
    b = compute_selective_metrics(Y, PASSED, -U)
    assert (a["fp_count"], a["pass_count"]) == (b["fp_count"], b["pass_count"])


def test_model_that_fails_everything_is_visible_in_fp():
    """Tỷ lệ lọt 0% nhưng FP bằng toàn bộ ảnh sạch, nên phải in cả hai."""
    m = compute_selective_metrics(Y, np.zeros(10, bool), U)
    assert (m["pass_count"], m["fp_count"]) == (0, 6)
    assert m["in_pass"][0.10]["residual_fn_rate"] == 0.0
    assert m["in_pass"][0.10]["referred_count"] == 0
    assert math.isnan(m["in_pass"][0.10]["fn_caught_in_pass_rate"])
    assert math.isnan(m["failure_auroc_pass"])


# ---------- Hiệu chuẩn cấp pixel ----------

def test_ece_hand_value():
    probs = torch.tensor([[[0.9, 0.9, 0.1, 0.1]]])
    targets = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    # Ô 0,9: |0,9 - 0,5| = 0,4; ô 0,1: |0,1 - 0| = 0,1; trung bình 0,25.
    assert compute_ece(probs, targets, torch.ones_like(probs)) == pytest.approx(0.25, abs=1e-6)


def _random_maps(seed=0):
    g = torch.Generator().manual_seed(seed)
    logit = torch.randn(4, 64, 32, generator=g) * 3 - 3
    targets = (torch.rand(4, 64, 32, generator=g) < torch.sigmoid(logit * 0.7)).float()
    mask = torch.ones_like(targets)
    mask[:, 50:, :] = 0
    return torch.sigmoid(logit), targets, mask


def test_histogram_metrics_match_direct_computation():
    p, y, m = _random_maps()
    out = metrics_from_histogram(pixel_histogram(p, y, m))
    pv, yv = p[m.bool()].double(), y[m.bool()].double()
    assert out["brier"] == pytest.approx(((pv - yv) ** 2).mean().item(), abs=1e-4)
    nll = -(yv * pv.log() + (1 - yv) * (1 - pv).log()).mean().item()
    assert out["nll"] == pytest.approx(nll, abs=1e-4)
    assert out["auprc"] == pytest.approx(average_precision(yv.numpy(), pv.numpy()), abs=1e-3)
    assert out["ece"] == pytest.approx(compute_ece(p, y, m), abs=2e-3)


def test_histograms_of_batches_can_be_summed():
    p, y, m = _random_maps()
    whole = pixel_histogram(p, y, m)
    parts = pixel_histogram(p[:1], y[:1], m[:1]) + pixel_histogram(p[1:], y[1:], m[1:])
    assert torch.equal(whole, parts)


def test_saturated_probabilities_stay_finite():
    p = torch.tensor([[[0.0, 1.0]]])
    out = metrics_from_histogram(pixel_histogram(p, torch.tensor([[[0.0, 1.0]]]), torch.ones(1, 1, 2)))
    assert all(math.isfinite(v) for v in out.values())


def test_padding_never_changes_pixel_metrics():
    p, y, m = _random_maps()
    p2, y2 = p.clone(), y.clone()
    p2[:, 50:, :] = 1.0
    y2[:, 50:, :] = 1.0
    assert torch.equal(pixel_histogram(p, y, m), pixel_histogram(p2, y2, m))
    assert compute_ece(p, y, m) == compute_ece(p2, y2, m)
    assert torch.equal(get_defect_band_mask(y, m), get_defect_band_mask(y2, m))


def test_defect_band_mask_radius():
    y = torch.zeros(2, 64, 64)
    y[0, 32, 32] = 1
    band = get_defect_band_mask(y, torch.ones_like(y), radius=15)
    assert band.dtype == torch.bool
    assert band[0].sum().item() == 31 * 31           # ô vuông cạnh 2 * 15 + 1
    assert band[0, 32, 47] and not band[0, 32, 48]
    assert band[1].sum().item() == 0                 # ảnh sạch không có dải


def test_histogram_metrics_with_temperature_match_direct_computation():
    p, y, m = _random_maps()
    T = 2.5
    p_t = torch.sigmoid(torch.logit(p.double()) / T)
    hist = pixel_histogram(p, y, m)
    out = metrics_from_histogram(hist, temperature=T)
    pv, yv = p_t[m.bool()], y[m.bool()].double()
    nll = -(yv * pv.log() + (1 - yv) * (1 - pv).log()).mean().item()
    assert out["nll"] == pytest.approx(nll, abs=2e-3)
    assert out["auprc"] == pytest.approx(metrics_from_histogram(hist)["auprc"])  # T không đổi thứ hạng
