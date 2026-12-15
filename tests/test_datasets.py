"""Test cho src/datasets.py và scripts/prepare_mt.py (Magnetic Tile) với ảnh giả."""
import json

import numpy as np
import pytest
from PIL import Image

from scripts import prepare_mt
from scripts.runs import list_runs
from src.checkpoints import run_name
from src.datasets import DATASETS, get_dataset


def test_registry_has_both_datasets_with_frames_divisible_by_32():
    assert set(DATASETS) == {"ksdd2", "mt"}
    for spec in DATASETS.values():
        assert all(v % 32 == 0 for v in spec.pad_size)
    assert get_dataset("ksdd2").split_file.name == "split.json"
    assert get_dataset("mt").split_file.parent.name == "mt"
    with pytest.raises(SystemExit):
        get_dataset("mvtec")


@pytest.mark.parametrize("lam", [None, 0.1])
def test_run_names_match_runs_py(lam):
    """evaluate.py tìm checkpoint theo run_name; runs.py tạo thư mục theo list_runs. Hai bên phải trùng tên."""
    cfg = {"lambda_max": lam, "pilot_lambdas": [0.1, 1.0], "epochs": 3, "owners": {"A": [0, 1], "B": [2, 3, 4]}}
    created = {r.name for r in list_runs(cfg) if r.ready}
    expected = {run_name("base", s, lam) for s in range(5)}
    if lam is not None:
        expected |= {run_name("edl", s, lam) for s in range(5)}
    assert expected <= created


# ---------- Magnetic Tile ----------

def _write_raw(root, counts, rng):
    """Cấu trúc gốc: MT_<loại>/Imgs/<tên>.jpg và mask <tên>.png. Mask có viền mờ như bản thật."""
    for kind, n in counts.items():
        folder = root / f"MT_{kind}" / "Imgs"
        folder.mkdir(parents=True)
        for i in range(n):
            h, w = rng.integers(200, 400), rng.integers(100, 600)
            Image.fromarray(rng.integers(0, 255, (h, w), dtype=np.uint8)).save(folder / f"exp_{kind}_{i}.jpg")
            mask = np.zeros((h, w), np.uint8)
            if kind != "Free":
                mask[20:40, 20:50] = 255
                mask[19, 20:50] = 90                       # viền mờ dưới ngưỡng
            Image.fromarray(mask).save(folder / f"exp_{kind}_{i}.png")


@pytest.fixture
def raw(tmp_path):
    rng = np.random.default_rng(0)
    counts = {"Blowhole": 10, "Crack": 5, "Free": 30}
    _write_raw(tmp_path / "raw", counts, rng)
    empty = tmp_path / "raw" / "MT_Crack" / "Imgs" / "exp_Crack_0.png"   # mask thiếu nhãn như 4 ảnh Uneven
    Image.fromarray(np.zeros(Image.open(empty).size[::-1], np.uint8)).save(empty)
    return tmp_path / "raw"


def _prepare(raw, tmp_path):
    out, cfg = tmp_path / "MagneticTile", tmp_path / "configs"
    code = prepare_mt.main(["--raw", str(raw), "--out", str(out), "--configs", str(cfg)])
    return code, out, cfg


def test_conversion_layout_and_labels(raw, tmp_path):
    code, out, cfg = _prepare(raw, tmp_path)
    assert code == 0
    report = json.loads((cfg / "data_report.json").read_text(encoding="utf-8"))
    assert report["ignored_files"] == ["MT_Crack/Imgs/exp_Crack_0.jpg"]
    total = report["counts"]
    assert total["train"]["defect"] + total["test"]["defect"] == 14
    assert total["train"]["clean"] + total["test"]["clean"] == 30
    mask = np.array(Image.open(next((out / "train").glob("*_GT.png"))))
    assert set(np.unique(mask)) <= {0, 255}
    sources = json.loads((cfg / "source_ids.json").read_text(encoding="utf-8"))
    assert len(sources) == 44 and all(v.endswith(".jpg") for v in sources.values())


def test_split_is_stratified_by_defect_type_and_disjoint(raw, tmp_path):
    _, out, cfg = _prepare(raw, tmp_path)
    split = json.loads((cfg / "split.json").read_text(encoding="utf-8"))
    sources = json.loads((cfg / "source_ids.json").read_text(encoding="utf-8"))
    test_ids = {p.stem for p in (out / "test").glob("*.png") if not p.stem.endswith("_GT")}
    train, val = set(split["train"]), set(split["val"])
    assert not (train & val) and not (train & test_ids) and not (val & test_ids)
    assert train | val | test_ids == set(sources)
    kind = lambda i: sources[i].split("/")[0]  # noqa: E731
    assert sum(kind(i) == "MT_Blowhole" for i in test_ids) == 2      # 20% của 10
    assert sum(kind(i) == "MT_Free" for i in test_ids) == 6          # 20% của 30


def test_k_is_the_25th_percentile_of_train_defect_area(raw, tmp_path):
    _, out, cfg = _prepare(raw, tmp_path)
    report = json.loads((cfg / "data_report.json").read_text(encoding="utf-8"))
    assert report["K"] == 20 * 30                                     # mọi ô lỗi giả rộng 20x30, viền mờ bị bỏ
    assert report["pad_size_hw"] == list(get_dataset("mt").pad_size)


def test_conversion_is_deterministic(raw, tmp_path):
    _, _, cfg1 = _prepare(raw, tmp_path / "a")
    _, _, cfg2 = _prepare(raw, tmp_path / "b")
    for name in ("split.json", "source_ids.json"):
        assert (cfg1 / name).read_text(encoding="utf-8") == (cfg2 / name).read_text(encoding="utf-8")


def test_image_larger_than_frame_is_refused(tmp_path):
    rng = np.random.default_rng(1)
    _write_raw(tmp_path / "raw", {"Free": 3}, rng)
    big = tmp_path / "raw" / "MT_Free" / "Imgs" / "exp_Free_0.jpg"
    Image.fromarray(np.zeros((500, 700), np.uint8)).save(big)
    Image.fromarray(np.zeros((500, 700), np.uint8)).save(big.with_suffix(".png"))
    with pytest.raises(ValueError, match="khung"):
        _prepare(tmp_path / "raw", tmp_path)
