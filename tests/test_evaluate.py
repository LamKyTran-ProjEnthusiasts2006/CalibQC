"""Test cho scripts/evaluate.py, scripts/calibrate_and_lock.py và src/checkpoints.py trên dữ liệu giả."""
import csv
import json
import math

import numpy as np
import pytest

from scripts import calibrate_and_lock, evaluate
from src.checkpoints import run_name
from src.decision import threshold_at_fpr
from src.metrics import pixel_histogram

N_VAL = 8
METHOD_ROWS = {"softmax": 2, "mc_dropout": 2, "ensemble": 1, "edl": 2}   # với 2 seed


def _rows(out):
    with open(out / "results.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _evaluate(small_data, fake_runs, out, *extra, conditions=("clean",), split="val"):
    root, split_file = small_data
    args = ["--split", split, "--runs-dir", str(fake_runs), "--data", str(root), "--out", str(out),
            "--seeds", "0", "1", "--lambda-max", "0.1", "--mc-passes", "3", "--batch-size", "4",
            "--workers", "0", "--split-file", str(split_file), "--conditions", *conditions, *extra]
    return evaluate.main(args)


def test_run_names_follow_runs_json():
    assert run_name("base", 3, None) == "base_seed3"
    assert run_name("edl", 0, 0.1) == "edl_lam0.1_seed0"
    assert run_name("edl", 2, 0.1) == "edl_lam0.1_seed2"


def test_evaluate_writes_one_row_per_image_method_seed_and_condition(small_data, fake_runs, tmp_path):
    out = tmp_path / "val"
    assert _evaluate(small_data, fake_runs, out, conditions=("clean", "gaussian_noise:3")) == 0
    rows = _rows(out)
    assert len(rows) == N_VAL * 2 * sum(METHOD_ROWS.values())
    for method, n in METHOD_ROWS.items():
        assert len({r["seed"] for r in rows if r["method"] == method}) == n
    for r in rows:
        assert 0 <= float(r["s"]) <= 1 and not math.isnan(float(r["u_qfr_entropy"]))
        assert float(r["brightness"]) > 0
    assert all(not math.isnan(float(r["u_qfr_mi"])) for r in rows if r["method"] in ("mc_dropout", "ensemble"))
    assert all(not math.isnan(float(r["u_qfr_vacuity"])) for r in rows if r["method"] == "edl")
    assert {r["has_defect"] for r in rows} == {"0", "1"}


def test_histograms_count_every_real_pixel(small_data, fake_runs, tmp_path):
    out = tmp_path / "val"
    _evaluate(small_data, fake_runs, out)
    hist = np.load(out / "histograms.npz")
    assert hist["softmax|0|clean|0|all"].sum() == N_VAL * 60 * 30
    assert hist["edl|1|clean|0|band"].sum() <= N_VAL * 60 * 30
    pixels = np.load(out / "edl_pixels.npz")
    assert set(pixels["edl|0|clean|0|vacuity"].shape) == {N_VAL * evaluate.PIXELS_PER_IMAGE}


def test_noise_changes_scores_but_not_labels(small_data, fake_runs, tmp_path):
    out = tmp_path / "val"
    _evaluate(small_data, fake_runs, out, conditions=("clean", "gaussian_noise:3"))
    rows = _rows(out)
    key = lambda r: (r["image_id"], r["method"], r["seed"])  # noqa: E731
    clean = {key(r): r for r in rows if r["shift"] == "clean"}
    noisy = [r for r in rows if r["shift"] == "gaussian_noise"]
    assert any(r["s"] != clean[key(r)]["s"] for r in noisy)
    assert all(r["has_defect"] == clean[key(r)]["has_defect"] for r in noisy)


def test_finished_conditions_are_not_recomputed(small_data, fake_runs, tmp_path, monkeypatch):
    """Phiên Colab bị ngắt: chạy lại chỉ làm phần còn thiếu."""
    out = tmp_path / "val"
    _evaluate(small_data, fake_runs, out)
    monkeypatch.setattr(evaluate, "evaluate_condition", lambda *a, **k: pytest.fail("chấm lại điều kiện đã xong"))
    assert _evaluate(small_data, fake_runs, out) == 0


def test_test_split_needs_a_locked_checkout(small_data, fake_runs, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="locked"):
        _evaluate(small_data, fake_runs, tmp_path / "t", split="test")
    locked = tmp_path / "locked.json"
    locked.write_text(json.dumps({"partial": False}))
    monkeypatch.setattr(evaluate, "git", lambda *args: "" if args[0] == "status" else "abc")
    with pytest.raises(SystemExit, match="tag"):
        _evaluate(small_data, fake_runs, tmp_path / "t", "--locked", str(locked), split="test")


# ---------- calibrate_and_lock ----------

def test_temperature_fit_recovers_the_true_temperature():
    rng = np.random.default_rng(0)
    d = rng.normal(0, 6, 200_000)                       # logit z1 - z0 của mô hình quá tự tin
    y = rng.random(d.size) < 1 / (1 + np.exp(-d / 3.0))  # nhãn sinh từ T thật = 3
    p = 1 / (1 + np.exp(-d))
    import torch
    hist = pixel_histogram(torch.tensor(p)[None, None], torch.tensor(y, dtype=torch.float)[None, None],
                           torch.ones(1, 1, d.size))
    assert calibrate_and_lock.fit_temperature(hist.numpy()) == pytest.approx(3.0, rel=0.05)


def _lock(small_data, fake_runs, tmp_path, *extra):
    root, split_file = small_data
    _evaluate(small_data, fake_runs, tmp_path / "val")
    out = tmp_path / "locked.json"
    code = calibrate_and_lock.main(["--val-results", str(tmp_path / "val"), "--data", str(root),
                                    "--split-file", str(split_file), "--out", str(out), *extra])
    return code, out


def test_partial_lock_is_refused_unless_asked(small_data, fake_runs, tmp_path):
    code, out = _lock(small_data, fake_runs, tmp_path)
    assert code == 1 and not out.exists()


def test_lock_contains_every_parameter(small_data, fake_runs, tmp_path):
    code, out = _lock(small_data, fake_runs, tmp_path, "--allow-partial")
    assert code == 0
    locked = json.loads(out.read_text(encoding="utf-8"))
    assert locked["partial"] is True
    for key in ("K", "pad_size", "lambda_max", "shift_params", "mc_passes", "T", "tau", "theta",
                "quality_bounds", "primary_comparisons", "product_rule", "fpr", "budgets"):
        assert key in locked, key
    assert set(locked["tau"]) == set(METHOD_ROWS)
    assert set(locked["T"]) == {"0", "1"} and all(t > 0 for t in locked["T"].values())
    assert set(locked["theta"]) == {"softmax", "mc_dropout", "edl"}
    assert set(locked["theta"]["edl"]["0"]) == {"0.05", "0.1", "0.2"}


def test_tau_matches_five_percent_false_alarms_on_clean_val(small_data, fake_runs, tmp_path):
    _, out = _lock(small_data, fake_runs, tmp_path, "--allow-partial")
    locked = json.loads(out.read_text(encoding="utf-8"))
    rows = [r for r in _rows(tmp_path / "val") if r["method"] == "softmax" and r["seed"] == "0"]
    clean = [float(r["s"]) for r in rows if r["has_defect"] == "0"]
    assert locked["tau"]["softmax"]["0"] == threshold_at_fpr(clean, 0.05)


def test_meta_and_lock_record_dataset_and_frame(small_data, fake_runs, tmp_path):
    _, out = _lock(small_data, fake_runs, tmp_path, "--allow-partial")
    locked = json.loads(out.read_text(encoding="utf-8"))
    meta = json.loads((tmp_path / "val" / "meta.json").read_text(encoding="utf-8"))
    assert meta["dataset"] == locked["dataset"] == "ksdd2"
    assert locked["pad_size"] == [64, 32]
