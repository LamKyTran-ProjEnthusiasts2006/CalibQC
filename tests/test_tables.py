"""Test cho scripts/make_tables_figures.py trên kết quả giả từ evaluate.py."""
import json
import math

import numpy as np
import pytest

from scripts import calibrate_and_lock, evaluate, make_tables_figures
from scripts.make_tables_figures import spearman


def test_spearman_hand_values():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9487, abs=1e-4)  # có hoà


@pytest.fixture
def results(small_data, fake_runs, tmp_path):
    root, split_file = small_data
    common = ["--runs-dir", str(fake_runs), "--data", str(root), "--seeds", "0", "1", "--lambda-max", "0.1",
              "--mc-passes", "3", "--batch-size", "4", "--workers", "0", "--split-file", str(split_file)]
    evaluate.main(["--split", "val", "--out", str(tmp_path / "val"), "--conditions", "clean", *common])
    locked = tmp_path / "locked.json"
    calibrate_and_lock.main(["--val-results", str(tmp_path / "val"), "--data", str(root), "--split-file",
                             str(split_file), "--out", str(locked), "--allow-partial"])
    # Chấm "Test" trên Val để không phải giả tag locked; bảng chỉ cần một thư mục kết quả.
    evaluate.main(["--split", "val", "--out", str(tmp_path / "test"), "--locked", str(locked),
                   "--conditions", "clean", "gaussian_noise:3", "low_contrast:3", *common])
    return tmp_path / "test", locked


def test_tables_figures_and_product_choice_are_written(results, tmp_path):
    test_dir, locked = results
    out = tmp_path / "tables"
    assert make_tables_figures.main(["--results", str(test_dir), "--locked", str(locked), "--out", str(out),
                                     "--n-boot", "20"]) == 0
    for name in ("tables.md", "tables.tex", "numbers.json", "stats.json", "product_choice.json",
                 "fig_budget.png", "fig_reliability.png"):
        assert (out / name).exists(), name

    numbers = json.loads((out / "numbers.json").read_text(encoding="utf-8"))
    assert set(numbers["rq1"]) == {"softmax", "temperature_scaling", "mc_dropout", "ensemble", "edl"}
    assert all(math.isfinite(v[0]) for v in numbers["rq1"]["softmax"].values())
    assert set(numbers["rq2"]["mc_vs_margin"]) >= {"gaussian_noise", "low_contrast", "shift_mean"}
    assert 0 <= numbers["rq2"]["mc_vs_margin"]["shift_mean"]["rate_a"] <= 1

    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in stats] == ["mc_vs_margin", "vacuity_vs_margin", "vacuity_vs_entropy"]
    assert all(c["p"] <= c["p_holm"] <= 1 for c in stats)

    choice = json.loads((out / "product_choice.json").read_text(encoding="utf-8"))
    assert choice["method"] in ("softmax", "mc_dropout", "edl")

    product = numbers["product"]["softmax"]
    assert set(product) >= {"clean", "gaussian_noise:3"}
    assert 0 <= product["clean"]["review_rate"] <= 1
    assert "| Softmax |" in (out / "tables.md").read_text(encoding="utf-8")


def test_partial_results_are_labelled(results, tmp_path):
    test_dir, locked = results
    out = tmp_path / "tables"
    make_tables_figures.main(["--results", str(test_dir), "--locked", str(locked), "--out", str(out), "--n-boot", "5"])
    assert "PARTIAL" in (out / "tables.md").read_text(encoding="utf-8")
