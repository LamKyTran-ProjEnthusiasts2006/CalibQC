"""Test cho scripts/prepare_data.py trên một bộ dữ liệu giả nhỏ."""
import json

import numpy as np
import pytest
from PIL import Image

from scripts.prepare_data import (
    compute_k,
    find_duplicates,
    list_pairs,
    main,
    recommended_pad,
    scan_folder,
    stratified_split,
)


def _write(folder, name, area=0, size=(40, 20), seed=0):
    """Ghi một cặp ảnh và mask; `area` là số pixel lỗi."""
    folder.mkdir(parents=True, exist_ok=True)
    h, w = size
    img = np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)
    gt = np.zeros(h * w, np.uint8)
    gt[:area] = 255
    Image.fromarray(img).save(folder / f"{name}.png")
    Image.fromarray(gt.reshape(h, w)).save(folder / f"{name}_GT.png")


def test_list_pairs_ignores_the_stray_copy(tmp_path):
    """File zip gốc có lẫn 'train/10301 (copy).png'. Đọc cả bản này là rò rỉ dữ liệu."""
    _write(tmp_path, "10301")
    (tmp_path / "10301 (copy).png").write_bytes((tmp_path / "10301.png").read_bytes())
    (tmp_path / "10301_GT (copy).png").write_bytes((tmp_path / "10301_GT.png").read_bytes())
    pairs, ignored = list_pairs(tmp_path)
    assert list(pairs) == ["10301"]
    assert ignored == ["10301 (copy).png", "10301_GT (copy).png"]


def test_list_pairs_fails_when_mask_is_missing(tmp_path):
    _write(tmp_path, "10000")
    (tmp_path / "10000_GT.png").unlink()
    with pytest.raises(FileNotFoundError):
        list_pairs(tmp_path)


def test_scan_folder_reads_label_area_and_size(tmp_path):
    _write(tmp_path, "1", area=7, seed=1)
    _write(tmp_path, "2", area=0, seed=2)
    rec = scan_folder(tmp_path)[0]
    assert (rec["1"]["area"], rec["2"]["area"]) == (7, 0)
    assert (rec["1"]["height"], rec["1"]["width"]) == (40, 20)


def test_find_duplicates_compares_pixels_across_folders(tmp_path):
    _write(tmp_path / "train", "1", seed=5)
    _write(tmp_path / "test", "9", seed=5)
    _write(tmp_path / "test", "8", seed=6)
    records = {s: scan_folder(tmp_path / s)[0] for s in ("train", "test")}
    assert find_duplicates(records) == [["test/9", "train/1"]]


def test_stratified_split_matches_plan_and_is_reproducible():
    labels = {str(i): i < 246 for i in range(2331)}
    train, val = stratified_split(labels)
    assert (len(train), len(val)) == (1865, 466)
    assert (sum(labels[i] for i in train), sum(labels[i] for i in val)) == (197, 49)
    assert not set(train) & set(val)
    assert (train, val) == stratified_split(dict(reversed(labels.items())))


def test_compute_k_uses_defect_images_only():
    assert compute_k([0, 0, 0, 100, 200, 300, 400, 500]) == 200
    with pytest.raises(ValueError):
        compute_k([0, 0])


def test_recommended_pad_is_multiple_of_32():
    assert recommended_pad(630, 230) == (640, 256)
    assert recommended_pad(641, 256) == (672, 256)


def test_main_stops_when_counts_do_not_match(tmp_path):
    _write(tmp_path / "data" / "train", "1", area=3)
    _write(tmp_path / "data" / "test", "2", seed=1)
    out = tmp_path / "configs"
    assert main(["--root", str(tmp_path / "data"), "--out", str(out)]) == 1
    assert not (out / "split.json").exists()


def test_main_writes_split_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.prepare_data.EXPECTED", {"train": (10, 20), "test": (2, 3)})
    for i in range(30):
        _write(tmp_path / "data" / "train", str(i), area=50 + i if i < 10 else 0, seed=i)
    for i in range(5):
        _write(tmp_path / "data" / "test", str(100 + i), area=9 if i < 2 else 0, seed=100 + i)
    out = tmp_path / "configs"
    assert main(["--root", str(tmp_path / "data"), "--out", str(out), "--preview", str(tmp_path / "p.png")]) == 0

    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    report = json.loads((out / "data_report.json").read_text(encoding="utf-8"))
    assert (len(split["train"]), len(split["val"])) == (24, 6)
    # K chỉ được tính trên phần Train, không nhìn vào Val hay Test.
    areas = [50 + int(i) for i in split["train"] if int(i) < 10]
    assert report["K"] == compute_k(areas)
    assert (tmp_path / "p.png").exists()
