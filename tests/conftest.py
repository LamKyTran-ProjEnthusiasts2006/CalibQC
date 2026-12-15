"""Dữ liệu giả dùng chung: ảnh nhỏ, khung 64x32, mô hình chưa train."""
import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image

from src import dataset, datasets
from src.model import CalibUNet


def write_images(folder, n, start=0, rng=None):
    """n ảnh 60x30, ảnh chẵn có một ô lỗi sáng. Trả về danh sách id."""
    rng = rng or np.random.default_rng(start)
    folder.mkdir(parents=True, exist_ok=True)
    ids = []
    for i in range(start, start + n):
        img = rng.integers(40, 60, (60, 30, 3), dtype=np.uint8)
        mask = np.zeros((60, 30), np.uint8)
        if i % 2 == 0:
            top, left = rng.integers(5, 35), rng.integers(2, 10)
            img[top:top + 16, left:left + 16] = 200
            mask[top:top + 16, left:left + 16] = 255
        Image.fromarray(img).save(folder / f"{i}.png")
        Image.fromarray(mask).save(folder / f"{i}_GT.png")
        ids.append(str(i))
    return ids


@pytest.fixture
def small_data(tmp_path, monkeypatch):
    """train/ có 8 ảnh Train và 8 ảnh Val; test/ có 6 ảnh. Trả về (root, split_file)."""
    root = tmp_path / "data"
    ids = write_images(root / "train", 16)
    write_images(root / "test", 6, start=100)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ids[:8], "val": ids[8:]}))
    real_k = json.loads(datasets.get_dataset("ksdd2").report_file.read_text(encoding="utf-8"))["K"]
    (tmp_path / "data_report.json").write_text(json.dumps({"K": real_k}))
    monkeypatch.setattr(dataset, "PAD_SIZE", (64, 32))
    monkeypatch.setitem(datasets.DATASETS, "ksdd2", replace(datasets.DATASETS["ksdd2"], data_root=root,
                                                             config_dir=tmp_path, pad_size=(64, 32)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return root, split


@pytest.fixture
def fake_runs(tmp_path):
    """Thư mục runs có best_weights.pt của mô hình chưa train: base seed 0, 1; EDL (lambda 0,1) seed 0, 1."""
    runs = tmp_path / "runs"
    for i, name in enumerate(["base_seed0", "base_seed1", "edl_lam0.1_seed0", "edl_lam0.1_seed1"]):
        torch.manual_seed(i)
        (runs / name).mkdir(parents=True)
        torch.save(CalibUNet(pretrained=False).state_dict(), runs / name / "best_weights.pt")
    return runs
