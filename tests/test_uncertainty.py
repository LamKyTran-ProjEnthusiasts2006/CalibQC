"""Test cho src/uncertainty.py. Giá trị kỳ vọng tính tay được."""
import math

import pytest
import torch

from src.model import CalibUNet
from src.uncertainty import (
    aggregate_plm,
    aggregate_qfr_floor,
    binary_entropy,
    image_defect_score,
    margin_score,
    mc_dropout_samples,
    predict_edl,
    predict_from_samples,
    predict_softmax,
)


def _rank(x):
    return x.flatten().argsort(stable=True)


# ---------- Bản đồ pixel ----------

def test_binary_entropy_hand_values():
    h = binary_entropy(torch.tensor([0.0, 0.5, 1.0, 0.1]))
    expected = [0.0, math.log(2), 0.0, -(0.1 * math.log(0.1) + 0.9 * math.log(0.9))]
    assert h.tolist() == pytest.approx(expected, abs=1e-6)


def test_predict_softmax_hand_values():
    logits = torch.tensor([0.0, math.log(3.0)]).view(1, 2, 1, 1)
    out = predict_softmax(logits)
    assert out["prob_fg"].item() == pytest.approx(0.75)
    assert out["prob_fg"].shape == out["entropy"].shape == (1, 1, 1)
    assert predict_softmax(logits, temperature=2.0)["prob_fg"].item() == pytest.approx(3**0.5 / (1 + 3**0.5))


def test_temperature_keeps_entropy_ranking():
    z = torch.randn(1, 2, 20, 20, generator=torch.Generator().manual_seed(0)) * 2
    a, b = predict_softmax(z)["entropy"], predict_softmax(z, temperature=2.5)["entropy"]
    assert torch.equal(_rank(a), _rank(b))


def test_predict_edl_hand_values():
    logits = torch.tensor([[-50.0, 98.0], [-50.0, -50.0]]).T.view(1, 2, 1, 2)
    out = predict_edl(logits)
    assert out["prob_fg"].flatten().tolist() == pytest.approx([0.99, 0.5], abs=1e-5)
    assert out["vacuity"].flatten().tolist() == pytest.approx([0.02, 1.0], abs=1e-5)
    assert out["entropy"][0, 0, 1].item() == pytest.approx(math.log(2), abs=1e-6)


def test_vacuity_and_entropy_rank_the_same_without_defect_evidence():
    """Cơ chế khiến RQ3 có thể hoà: e1 = 0 thì vacuity = 2 * p1."""
    z = torch.stack([torch.linspace(-3, 12, 200), torch.full((200,), -50.0)]).view(1, 2, 1, 200)
    out = predict_edl(z)
    assert torch.allclose(out["vacuity"], 2 * out["prob_fg"])
    assert torch.equal(_rank(out["vacuity"]), _rank(out["entropy"]))


def test_vacuity_and_entropy_differ_when_both_classes_have_evidence():
    z = torch.tensor([[40.0, 40.0], [-50.0, -50.0]]).T.view(1, 2, 1, 2)
    out = predict_edl(z)
    assert out["entropy"][0, 0, 0].item() == pytest.approx(out["entropy"][0, 0, 1].item())
    assert out["vacuity"][0, 0, 0] < 0.03 < out["vacuity"][0, 0, 1]


def test_predict_from_samples_hand_values():
    # Pixel 0: các lượt đồng ý ở 0,5. Pixel 1: các lượt chắc chắn nhưng trái ngược nhau.
    samples = torch.tensor([[0.5, 0.0], [0.5, 1.0]]).view(2, 1, 1, 2)
    out = predict_from_samples(samples)
    assert out["prob_fg"].flatten().tolist() == pytest.approx([0.5, 0.5])
    assert out["entropy"].flatten().tolist() == pytest.approx([math.log(2)] * 2)
    assert out["mutual_info"].flatten().tolist() == pytest.approx([0.0, math.log(2)], abs=1e-6)


def test_mc_dropout_samples_match_full_forward_passes():
    torch.manual_seed(0)
    model = CalibUNet(pretrained=False)
    x = torch.randn(2, 3, 64, 64)
    torch.manual_seed(5)
    samples = mc_dropout_samples(model, x, n_passes=3)
    assert samples.shape == (3, 2, 64, 64)
    assert not torch.equal(samples[0], samples[1])
    torch.manual_seed(5)
    with torch.no_grad():  # model đang ở chế độ MC sau lời gọi trên
        full = torch.stack([model(x).softmax(1)[:, 1] for _ in range(3)])
    assert torch.equal(samples, full)


# ---------- Gộp thành điểm cấp ảnh ----------

def test_defect_score_is_max_of_smoothed_probability():
    p = torch.zeros(2, 20, 20)
    p[0, 10, 10] = 1.0          # một pixel lẻ bị làm mượt còn 1/25
    p[1, 5:10, 5:10] = 0.8      # ô 5x5 đầy giữ nguyên 0,8
    s = image_defect_score(p, torch.ones(2, 20, 20))
    assert s.tolist() == pytest.approx([1 / 25, 0.8], abs=1e-6)


def test_defect_score_near_valid_border_averages_real_pixels_only():
    p, valid = torch.zeros(1, 20, 20), torch.zeros(1, 20, 20)
    valid[:, :10, :10] = 1
    p[:, 7:10, 7:10] = 0.6      # góc ảnh thật: cửa sổ quanh (9, 9) chỉ có 9 pixel thật, đều 0,6
    assert image_defect_score(p, valid).item() == pytest.approx(0.6, abs=1e-6)


def test_qfr_uses_floor_k_when_mask_is_empty():
    u = torch.zeros(1, 10, 10)
    u[0, 0, :4] = 1.0
    valid = torch.ones(1, 10, 10)
    assert aggregate_qfr_floor(u, torch.zeros(1, 10, 10), valid, k_floor=4).item() == 1.0
    assert aggregate_qfr_floor(u, torch.zeros(1, 10, 10), valid, k_floor=8).item() == 0.5


def test_qfr_uses_predicted_area_when_larger_than_k():
    u = torch.zeros(2, 10, 10)
    u[:, 0, :4] = 1.0
    p = torch.zeros(2, 10, 10)
    p[0, 5, :] = 0.5            # 10 pixel, ngưỡng 0,5 tính cả dấu bằng
    q = aggregate_qfr_floor(u, p, torch.ones(2, 10, 10), k_floor=4)
    assert q.tolist() == pytest.approx([0.4, 1.0])


def test_qfr_floor_never_exceeds_image_size():
    valid = torch.zeros(1, 10, 10)
    valid[:, :2, :2] = 1
    assert aggregate_qfr_floor(torch.ones(1, 10, 10), valid, valid, k_floor=1117).item() == 1.0


def test_plm_is_max_window_mean():
    u = torch.zeros(1, 64, 64)
    u[0, 20:36, 20:28] = 1.0    # nửa cửa sổ 16x16
    assert aggregate_plm(u, torch.ones(1, 64, 64)).item() == pytest.approx(0.5, abs=1e-6)


def test_plm_ignores_windows_that_cross_the_border():
    """Cửa sổ chỉ chạm vài pixel thật ở góc có trung bình rất nhiễu."""
    u, valid = torch.zeros(1, 64, 64), torch.zeros(1, 64, 64)
    valid[:, :40, :40] = 1
    u[0, 39, 39] = 1.0
    assert aggregate_plm(u, valid).item() == pytest.approx(1 / 256, abs=1e-6)


def test_margin_score_is_highest_at_threshold():
    assert margin_score(torch.tensor([0.1, 0.4, 0.5]), 0.4).tolist() == pytest.approx([-0.3, 0.0, -0.1])


def test_values_outside_valid_mask_never_matter():
    g = torch.Generator().manual_seed(0)
    u, p = torch.rand(2, 64, 64, generator=g), torch.rand(2, 64, 64, generator=g)
    valid = torch.ones(2, 64, 64, dtype=torch.uint8)
    valid[0, 50:], valid[1, :, 40:] = 0, 0
    u2, p2 = u.clone(), p.clone()
    u2[valid == 0], p2[valid == 0] = 1e6, 1e6
    for f in (
        lambda u, p: image_defect_score(p, valid),
        lambda u, p: aggregate_qfr_floor(u, p, valid, k_floor=100),
        lambda u, p: aggregate_plm(u, valid),
    ):
        assert torch.equal(f(u, p), f(u2, p2))
