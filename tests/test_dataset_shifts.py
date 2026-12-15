"""Test cho src/dataset.py với ảnh giả. Phần shifts.py thêm ở Ngày 3."""
import json
import math

import numpy as np
import pytest
import torch
from PIL import Image

from src.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    KolektorDataset,
    affine_transform,
    load_split_ids,
    make_dataset,
)

H, W = 600, 200  # ảnh gốc luôn nhỏ hơn khung 672x256


def _write_pair(folder, img_id, img, mask):
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(folder / f"{img_id}.png")
    Image.fromarray(mask).save(folder / f"{img_id}_GT.png")


@pytest.fixture
def root(tmp_path):
    """Ảnh 1 có lỗi: ô vuông trắng 40x40 trên nền xám, mask đúng ở ô đó. Ảnh 2 sạch."""
    img = np.full((H, W, 3), 50, np.uint8)
    img[300:340, 80:120] = 255
    mask = np.zeros((H, W), np.uint8)
    mask[300:340, 80:120] = 255
    _write_pair(tmp_path / "train", "1", img, mask)
    _write_pair(tmp_path / "train", "2", np.full((H, W, 3), 50, np.uint8), np.zeros((H, W), np.uint8))
    return tmp_path


def _denormalize(x):
    return x * torch.tensor(IMAGENET_STD).view(3, 1, 1) + torch.tensor(IMAGENET_MEAN).view(3, 1, 1)


# ---------- Đọc và đệm ----------

def test_item_shapes_and_padding(root):
    x, y, valid, img_id = KolektorDataset(root / "train", ["1", "2"])[0]
    assert (x.shape, y.shape, valid.shape) == ((3, 672, 256), (672, 256), (672, 256))
    assert img_id == "1"
    assert valid[:H, :W].all() and valid.sum() == H * W     # đệm ở góc dưới phải
    assert y.sum() == 40 * 40 and set(y.unique().tolist()) == {0, 1}


def test_pixels_are_scaled_then_normalized(root):
    x, _, valid, _ = KolektorDataset(root / "train", ["2"])[0]
    raw = _denormalize(x)
    assert torch.allclose(raw[:, valid.bool()], torch.tensor(50 / 255), atol=1e-6)
    assert torch.allclose(raw[:, ~valid.bool()], torch.tensor(0.0), atol=1e-6)  # đệm là pixel đen


def test_image_larger_than_frame_is_an_error(tmp_path):
    _write_pair(tmp_path, "9", np.zeros((673, 200, 3), np.uint8), np.zeros((673, 200), np.uint8))
    with pytest.raises(ValueError, match="9"):
        KolektorDataset(tmp_path, ["9"])[0]


def test_shift_is_applied_to_raw_image_before_padding(root):
    seen = {}

    def shift(img, img_id):
        seen[img_id] = (img.shape, img.dtype)
        return np.full_like(img, 255)

    x, _, valid, _ = KolektorDataset(root / "train", ["2"], shift=shift)[0]
    assert seen == {"2": ((H, W, 3), np.dtype("uint8"))}
    raw = _denormalize(x)
    assert torch.allclose(raw[:, valid.bool()], torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(raw[:, ~valid.bool()], torch.tensor(0.0), atol=1e-6)  # vùng đệm không bị shift


# ---------- Augmentation ----------

def test_no_augmentation_is_deterministic(root):
    ds = KolektorDataset(root / "train", ["1"])
    assert torch.equal(ds[0][0], ds[0][0])


def test_augmentation_moves_image_mask_and_valid_together(root):
    ds = KolektorDataset(root / "train", ["1"], augment=True)
    torch.manual_seed(0)
    plain = KolektorDataset(root / "train", ["1"])[0][1]
    changed = 0
    for _ in range(20):
        x, y, valid, _ = ds[0]
        bright = _denormalize(x)[0] > 0.6              # ô lỗi sáng 1,0; nền 0,2
        inter = (bright & (y == 1)).sum().item()
        union = (bright | (y == 1)).sum().item()
        assert inter / union > 0.93
        assert not (y.bool() & ~valid.bool()).any()
        raw = _denormalize(x)
        assert raw[:, ~valid.bool()].abs().max() < 1e-5  # ngoài ảnh luôn đen
        changed += not torch.equal(y, plain)
    assert changed >= 18


def test_augmentation_does_not_change_brightness(root):
    """Shift ánh sáng là thứ đem ra thử nghiệm, nên không được dạy trước cho mô hình."""
    torch.manual_seed(0)
    ds = KolektorDataset(root / "train", ["2"], augment=True)
    for _ in range(5):
        x, _, valid, _ = ds[0]
        # Bỏ 2 pixel sát mép, nơi nội suy trộn với vùng đen. Đệm 0 để mép khung cũng bị tính là mép.
        outside = torch.nn.functional.pad(1 - valid[None].float(), (2, 2, 2, 2), value=1.0)
        inner = torch.nn.functional.max_pool2d(outside, 5, stride=1)[0] == 0
        assert inner.sum() > 100_000
        assert torch.allclose(_denormalize(x)[:, inner], torch.tensor(50 / 255), atol=1e-4)


def test_rotation_keeps_angles_on_a_non_square_frame():
    """Khung 672x256 không vuông. Quên hiệu chỉnh tỷ lệ H/W thì phép xoay thành phép kéo méo."""
    line = torch.zeros(1, 672, 256)
    line[:, 136:536, 126:130] = 1                        # đoạn thẳng đứng dài 400
    out = affine_transform(line, angle_deg=5.0, shift_yx=(0.0, 0.0), mode="nearest")[0]
    top = out[150].nonzero().float().mean().item()
    bottom = out[520].nonzero().float().mean().item()
    assert abs(top - bottom) == pytest.approx((520 - 150) * math.tan(math.radians(5)), abs=2)
    assert out.sum().item() == pytest.approx(line.sum().item(), rel=0.03)  # xoay không đổi diện tích


def test_translation_is_in_pixels():
    img = torch.zeros(1, 672, 256)
    img[0, 100, 50] = 1
    out = affine_transform(img, angle_deg=0.0, shift_yx=(7.0, -3.0), mode="nearest")
    assert out[0].nonzero().tolist() == [[107, 47]]


# ---------- Chia tập ----------

def test_committed_split_matches_the_plan():
    ids = {s: load_split_ids(s) for s in ("train", "val")}
    assert (len(ids["train"]), len(ids["val"])) == (1865, 466)
    assert not set(ids["train"]) & set(ids["val"])


def test_make_dataset_reads_test_folder_without_split(root, tmp_path):
    blank = np.zeros((H, W), np.uint8)
    _write_pair(root / "test", "7", np.zeros((H, W, 3), np.uint8), blank)
    Image.fromarray(blank).save(root / "test" / "7 (copy).png")
    assert make_dataset(root, "test").ids == ["7"]


def test_make_dataset_uses_split_file_for_train_and_val(root, tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ["2"], "val": ["1"]}))
    assert make_dataset(root, "train", split_file=split).ids == ["2"]
    assert make_dataset(root, "val", split_file=split).ids == ["1"]
    with pytest.raises(ValueError):
        make_dataset(root, "tets", split_file=split)


def test_missing_images_are_reported_at_creation(root, tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ["1", "404"], "val": []}))
    with pytest.raises(FileNotFoundError, match="404"):
        make_dataset(root, "train", split_file=split)
