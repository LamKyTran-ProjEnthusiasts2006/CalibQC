"""Test cho phần sản phẩm: quality, decision, store, predictor, service."""
import math

import numpy as np
import pytest

from src.quality import QUALITY_NAMES, check_quality, fit_bounds, quality_metrics


# ======================================================================
# quality.py
# ======================================================================

def test_constant_image_has_no_contrast_and_no_detail():
    q = quality_metrics(np.full((50, 40, 3), 80, np.uint8))
    assert q == {"brightness": 80.0, "contrast": 0.0, "sharpness": 0.0, "glare": 0.0}


def test_glare_is_the_share_of_near_white_pixels():
    img = np.zeros((10, 10, 3), np.uint8)
    img[:2] = 255
    img[2, 0] = 249
    assert quality_metrics(img)["glare"] == pytest.approx(0.2)


def test_sharpness_is_laplacian_variance():
    img = np.zeros((5, 5, 3), np.uint8)
    img[2, 2] = 10
    # Laplacian 4 lân cận trên 3x3 ô trong: tâm -40, 4 ô kề +10, 4 ô chéo 0.
    lap = np.array([0, 10, 0, 10, -40, 10, 0, 10, 0], float)
    assert quality_metrics(img)["sharpness"] == pytest.approx(lap.var())


def test_blur_lowers_sharpness():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (60, 60, 3), dtype=np.uint8)
    blurred = ((img[:-2].astype(int) + img[1:-1] + img[2:]) // 3).astype(np.uint8)
    assert quality_metrics(blurred)["sharpness"] < quality_metrics(img[1:-1])["sharpness"]


def test_bounds_are_percentiles_of_each_metric():
    rows = [{"brightness": b, "contrast": 1.0, "sharpness": 2.0, "glare": 0.0} for b in range(201)]
    bounds = fit_bounds(rows, low=0.5, high=99.5)
    assert set(bounds) == set(QUALITY_NAMES)
    assert bounds["brightness"] == pytest.approx([1.0, 199.0])


def test_check_quality_explains_each_problem():
    bounds = {"brightness": [30, 60], "contrast": [5, 20], "sharpness": [10, 900], "glare": [0, 0.01]}
    ok = {"brightness": 44, "contrast": 10, "sharpness": 100, "glare": 0}
    assert check_quality(ok, bounds) == []
    bad = {**ok, "brightness": 12.0, "sharpness": 4.0}
    reasons = check_quality(bad, bounds)
    assert len(reasons) == 2
    assert reasons[0].startswith("độ sáng") and "12" in reasons[0] and "30" in reasons[0]
    assert reasons[1].startswith("độ nét")


# ======================================================================
# decision.py
# ======================================================================

from src.decision import (  # noqa: E402
    apply_product_rule,
    choose_theta,
    decide,
    threshold_at_fpr,
)


def test_fail_wins_over_everything():
    d = decide(s=0.9, tau=0.5, u=0.0, theta=0.3, quality_reasons=["độ sáng 3 < 20"])
    assert d.label == "FAIL" and "0.9" in d.reason


@pytest.mark.parametrize("u, reasons, label", [
    (0.4, [], "REVIEW"),           # bất định cao
    (0.1, ["độ nét 2 < 9"], "REVIEW"),  # ảnh bất thường
    (0.1, [], "PASS"),
    (0.3, [], "REVIEW"),           # đúng bằng θ thì chuyển kiểm
])
def test_pass_side_rules(u, reasons, label):
    d = decide(s=0.2, tau=0.5, u=u, theta=0.3, quality_reasons=reasons)
    assert d.label == label
    if reasons:
        assert reasons[0] in d.reason


def test_threshold_at_fpr_allows_at_most_the_budgeted_false_alarms():
    clean = np.arange(100) / 100            # 0,00 .. 0,99
    tau = threshold_at_fpr(clean, 0.05)
    assert (clean >= tau).sum() == 5
    assert threshold_at_fpr(np.full(40, 0.3), 0.05) > 0.3   # hoà: thà ít FAIL hơn là vượt 5%


def test_theta_sends_the_budgeted_share_of_all_images_to_review():
    u_pass = np.array([0.9, 0.1, 0.5, 0.7, 0.3])
    theta = choose_theta(u_pass, n_total=20, budget=0.10)   # 2 ảnh
    assert (u_pass >= theta).sum() == 2 and theta == pytest.approx(0.7)
    assert choose_theta(u_pass, n_total=20, budget=0.0) == np.inf
    assert choose_theta(u_pass, n_total=100, budget=0.5) == -np.inf  # ngân sách lớn hơn nhóm PASS


@pytest.mark.parametrize("comparisons, method", [
    ({"mc_vs_margin": (-0.03, 0.01), "vacuity_vs_margin": (-0.01, 0.20)}, "mc_dropout"),
    ({"mc_vs_margin": (-0.02, 0.01), "vacuity_vs_margin": (-0.05, 0.02)}, "edl"),
    ({"mc_vs_margin": (-0.02, 0.30), "vacuity_vs_margin": (0.01, 0.50)}, "softmax"),
    ({"mc_vs_margin": (0.04, 0.001), "vacuity_vs_margin": (0.01, 0.50)}, "softmax"),  # có ý nghĩa nhưng tệ hơn
])
def test_product_rule(comparisons, method):
    """Hiệu = tỷ lệ lọt của độ bất định trừ của Margin; âm nghĩa là độ bất định tốt hơn. p đã chỉnh Holm."""
    assert apply_product_rule(comparisons)["method"] == method


# ======================================================================
# predictor.py, app/store.py, app/service.py, app/simulator.py
# ======================================================================

import csv  # noqa: E402
import json  # noqa: E402

import torch  # noqa: E402

from app.service import InspectionService, quick_calibrate  # noqa: E402
from app.simulator import stream  # noqa: E402
from app.store import Store  # noqa: E402
from src.checkpoints import load_model  # noqa: E402
from src.predictor import Predictor  # noqa: E402


def _predictor(fake_runs, method="softmax", tau=0.5, theta=0.1):
    run = "edl_lam0.1_seed0" if method == "edl" else "base_seed0"
    k_floor = json.loads(open("configs/data_report.json", encoding="utf-8").read())["K"]  # như evaluate.py
    return Predictor(load_model(fake_runs / run, "cpu"), method, tau=tau, theta={"0.1": theta},
                     k_floor=k_floor, mc_passes=3)


@pytest.mark.parametrize("method, run", [("softmax", "base_seed0"), ("edl", "edl_lam0.1_seed0")])
def test_predictor_matches_evaluate_for_the_same_image(small_data, fake_runs, tmp_path, method, run):
    """Sản phẩm và báo cáo phải cho cùng điểm, nếu không thì số trong báo cáo không nói về sản phẩm."""
    from scripts import evaluate
    from src.dataset import make_dataset
    root, split_file = small_data
    evaluate.main(["--split", "val", "--runs-dir", str(fake_runs), "--data", str(root), "--out", str(tmp_path / "v"),
                   "--seeds", "0", "--lambda-max", "0.1", "--mc-passes", "3", "--workers", "0",
                   "--split-file", str(split_file), "--conditions", "clean"])
    with open(tmp_path / "v" / "results.csv", encoding="utf-8") as f:
        rows = {r["image_id"]: r for r in csv.DictReader(f) if r["method"] == method}
    ds = make_dataset(root, "val", split_file=split_file)
    pred = _predictor(fake_runs, method)
    for i in range(3):
        img, _, img_id = ds.load(i)
        out = pred.predict(img)
        assert out["s"] == pytest.approx(float(rows[img_id]["s"]), abs=1e-5)
        expected_u = (-abs(out["s"] - 0.5) if method == "softmax" else float(rows[img_id]["u_qfr_vacuity"]))
        assert out["u"] == pytest.approx(expected_u, abs=1e-5)
        assert out["prob"].shape == img.shape[:2] == out["unc"].shape


def test_store_round_trip_and_review(tmp_path):
    store = Store(tmp_path / "log.db")
    rid = store.add({"image_id": "7", "decision": "REVIEW", "reason": "u cao", "s": 0.3, "u": 0.4, "abnormal": 0})
    store.add({"image_id": "8", "decision": "PASS", "reason": "", "s": 0.1, "u": 0.0, "abnormal": 1})
    store.set_review(rid, 1)
    store.set_review(rid, 0)                         # bấm lại thì giữ lần sau
    reopened = Store(tmp_path / "log.db")
    (row,) = [r for r in reopened.recent(10) if r["id"] == rid]
    assert row["review_label"] == 0 and row["reviewed_at"]
    assert reopened.queue() == []                    # đã kiểm thì rời hàng chờ


def test_store_summary_counts_and_alerts(tmp_path):
    store = Store(tmp_path / "log.db")
    for i in range(10):
        store.add({"image_id": str(i), "decision": ["PASS", "FAIL", "REVIEW"][i % 3], "s": 0.1, "u": 0.1,
                   "abnormal": int(i >= 6)})
    summary = store.summary(window=5, budget=0.1)
    assert summary["total"] == 10 and summary["counts"] == {"PASS": 4, "FAIL": 3, "REVIEW": 3}
    assert summary["review_rate"] == pytest.approx(0.3)
    assert summary["abnormal_rate_window"] == pytest.approx(0.8)
    assert any("bất thường" in a for a in summary["alerts"]) and any("ngân sách" in a for a in summary["alerts"])


def test_queue_is_sorted_by_uncertainty(tmp_path):
    store = Store(tmp_path / "log.db")
    for u in (0.2, 0.9, 0.5):
        store.add({"image_id": str(u), "decision": "REVIEW", "s": 0.1, "u": u, "abnormal": 0})
    assert [r["u"] for r in store.queue()] == [0.9, 0.5, 0.2]


def test_simulator_streams_shifted_images_with_labels(small_data):
    root, split_file = small_data
    items = list(stream(root, "val", "low_contrast", 3, limit=3, split_file=split_file))
    assert len(items) == 3
    img_id, img, has_defect = items[0]
    assert img.dtype == np.uint8 and img.shape == (60, 30, 3) and has_defect in (0, 1)
    plain = next(iter(stream(root, "val", "clean", 0, limit=1, split_file=split_file)))[1]
    assert img.mean() < plain.mean()


def test_service_decides_logs_and_saves_maps(small_data, fake_runs, tmp_path):
    root, split_file = small_data
    bounds = {"brightness": [0, 255], "contrast": [0, 1e9], "sharpness": [0, 1e9], "glare": [0, 1]}
    service = InspectionService(_predictor(fake_runs, tau=2.0, theta=-1e9), bounds, Store(tmp_path / "db"),
                                tmp_path / "maps")
    img_id, img, label = next(iter(stream(root, "val", "clean", 0, limit=1, split_file=split_file)))
    rec = service.process(img, img_id, source="giả lập", true_label=label)
    assert rec["decision"] == "REVIEW"                       # s < 2 và u >= theta rất thấp
    assert all((tmp_path / "maps" / f"{rec['id']}_{k}.png").exists() for k in ("img", "prob", "unc"))
    assert service.store.queue()[0]["image_id"] == img_id

    dark = np.zeros_like(img)
    service.quality_bounds = {**bounds, "brightness": [30, 255]}
    service.predictor.theta = {"0.1": 1e9}
    rec = service.process(dark, "den", source="thư mục")
    assert rec["decision"] == "REVIEW" and "độ sáng" in rec["reason"] and rec["abnormal"] == 1


def test_quick_calibrate_gives_usable_thresholds(small_data, fake_runs):
    root, split_file = small_data
    pred = _predictor(fake_runs)
    cal = quick_calibrate(pred, root, split_file=split_file, n_val=8, n_train=8)
    assert math.isfinite(cal["tau"]) and set(cal["theta"]) == {"0.05", "0.1", "0.2"}
    assert set(cal["quality_bounds"]) == {"brightness", "contrast", "sharpness", "glare"}


def test_app_builds_without_launching(small_data, fake_runs, tmp_path):
    gr = pytest.importorskip("gradio")
    from app.__main__ import build_app
    root, split_file = small_data
    bounds = {"brightness": [0, 255], "contrast": [0, 1e9], "sharpness": [0, 1e9], "glare": [0, 1]}
    service = InspectionService(_predictor(fake_runs), bounds, Store(tmp_path / "db"), tmp_path / "maps")
    demo = build_app(service, root, split_file=split_file, info={"chế độ": "test"})
    assert isinstance(demo, gr.Blocks)


def test_frame_comes_from_the_dataset(small_data, fake_runs, tmp_path):
    """Sản phẩm cho Magnetic Tile dùng khung 416x640, không phải khung của KolektorSDD2."""
    pred = Predictor(load_model(fake_runs / "base_seed0", "cpu"), "softmax", tau=0.5, theta={"0.1": 0.0},
                     k_floor=10, pad_size=(64, 64))
    wide = np.zeros((40, 60, 3), np.uint8)               # vừa khung 64x64, không vừa khung 64x32 mặc định
    assert pred.predict(wide)["prob"].shape == (40, 60)
    bounds = {"brightness": [0, 255], "contrast": [0, 1e9], "sharpness": [0, 1e9], "glare": [0, 1]}
    service = InspectionService(pred, bounds, Store(tmp_path / "db"), tmp_path / "maps")
    with pytest.raises(ValueError, match="khung"):
        service.process(np.zeros((70, 30, 3), np.uint8), "cao", source="thư mục")
