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


# ======================================================================
# shifts.py
# ======================================================================

from src.shifts import CONDITIONS, SHIFT_PARAMS, apply_shift, make_shift  # noqa: E402


def _gray(value=100, h=200, w=120):
    return np.full((h, w, 3), value, np.uint8)


def test_there_are_13_conditions_clean_first():
    assert len(CONDITIONS) == 13 and CONDITIONS[0] == ("clean", 0)
    assert {t for t, _ in CONDITIONS[1:]} == set(SHIFT_PARAMS)
    assert make_shift("clean", 0) is None


@pytest.mark.parametrize("shift_type", list(SHIFT_PARAMS))
def test_same_id_type_and_severity_give_identical_images(shift_type):
    img = np.random.default_rng(0).integers(30, 90, (200, 120, 3), dtype=np.uint8)
    a, b = apply_shift(img, "10001", shift_type, 3), apply_shift(img, "10001", shift_type, 3)
    assert a.dtype == np.uint8 and a.shape == img.shape
    assert np.array_equal(a, b)
    assert not np.array_equal(a, img)


def test_noise_differs_between_images_and_has_the_requested_strength():
    img = _gray(128, 400, 200)
    a, b = apply_shift(img, "1", "gaussian_noise", 2), apply_shift(img, "2", "gaussian_noise", 2)
    assert not np.array_equal(a, b)
    assert a.astype(float).std() == pytest.approx(SHIFT_PARAMS["gaussian_noise"][1], rel=0.05)
    assert a.astype(float).mean() == pytest.approx(128, abs=1)


def test_noise_is_independent_per_channel():
    """KolektorSDD2 là ảnh màu; nhiễu cảm biến khác nhau ở từng kênh."""
    color = _gray(128, 400, 200)
    color[..., 2] = 131                                  # ba kênh lệch nhau như ảnh KolektorSDD2
    out = apply_shift(color, "1", "gaussian_noise", 3).astype(float)
    assert not np.array_equal(out[..., 0], out[..., 1])
    for c in range(3):
        assert out[..., c].std() == pytest.approx(SHIFT_PARAMS["gaussian_noise"][2], rel=0.05)


def test_low_contrast_scales_spread_and_shifts_brightness():
    img = np.random.default_rng(1).integers(60, 140, (300, 200, 3), dtype=np.uint8)
    factor, offset = SHIFT_PARAMS["low_contrast"][0]
    out = apply_shift(img, "1", "low_contrast", 1).astype(float)
    assert out.std() == pytest.approx(img.astype(float).std() * factor, rel=0.02)
    assert out.mean() == pytest.approx(img.astype(float).mean() + offset, abs=0.6)


def test_motion_blur_keeps_brightness_and_removes_detail():
    img = np.zeros((200, 120, 3), np.uint8)
    img[::4] = 200                                   # sọc ngang dày đặc
    out = apply_shift(img, "1", "motion_blur", 3).astype(float)
    assert out.mean() == pytest.approx(img.astype(float).mean(), rel=0.05)
    assert out.std() < img.astype(float).std() * 0.9
    assert apply_shift(_gray(77), "1", "motion_blur", 3).max() == 77  # ảnh đều thì không đổi


def test_glare_adds_a_bright_spot_and_leaves_far_pixels_alone():
    img = _gray(40, 600, 220)
    out = apply_shift(img, "1", "specular_glare", 1).astype(int) - 40
    assert out.max() == pytest.approx(SHIFT_PARAMS["specular_glare"][0], abs=2)
    peak = np.unravel_index(out[..., 0].argmax(), out.shape[:2])
    far = (peak[0] + 300) % 600
    assert out[far, peak[1], 0] == 0


@pytest.mark.parametrize("shift_type", ["gaussian_noise", "motion_blur", "specular_glare"])
def test_higher_severity_changes_the_image_more(shift_type):
    img = np.random.default_rng(2).integers(30, 90, (300, 200, 3), dtype=np.uint8)
    change = [np.abs(apply_shift(img, "5", shift_type, s).astype(int) - img).mean() for s in (1, 2, 3)]
    assert change[0] < change[1] < change[2]


def test_values_are_clipped_to_0_255():
    assert apply_shift(_gray(250), "1", "specular_glare", 3).max() == 255
    assert apply_shift(_gray(5), "1", "low_contrast", 3).min() == 0


def test_custom_parameters_override_defaults():
    params = {**SHIFT_PARAMS, "gaussian_noise": [0, 0, 0]}
    assert np.array_equal(apply_shift(_gray(100), "1", "gaussian_noise", 2, params), _gray(100))


def test_make_shift_plugs_into_the_dataset(root):
    ds = KolektorDataset(root / "train", ["2"], shift=make_shift("low_contrast", 3))
    raw = _denormalize(ds[0][0])
    factor, offset = SHIFT_PARAMS["low_contrast"][2]
    assert raw[:, ds[0][2].bool()].mean().item() * 255 == pytest.approx(50 + offset, abs=1)


def test_encode_matches_dataset_item(root):
    """Sản phẩm mã hoá ảnh bằng `encode`; phải ra đúng tensor mà mô hình đã thấy lúc chấm."""
    from src.dataset import encode, read_pair
    ds = KolektorDataset(root / "train", ["1"])
    x, y, valid, _ = ds[0]
    img, mask = read_pair(*ds.pairs["1"])
    x2, y2, valid2 = encode(img, mask)
    assert torch.equal(x, x2) and torch.equal(y, y2) and torch.equal(valid, valid2)
    x3, y3, _ = encode(img)                              # không có mask: y toàn 0
    assert torch.equal(x, x3) and y3.sum() == 0


def test_load_returns_the_shifted_raw_image(root):
    ds = KolektorDataset(root / "train", ["2"], shift=lambda img, i: img // 2)
    img, mask, img_id = ds.load(0)
    assert img.shape == (H, W, 3) and img.max() == 25 and img_id == "2" and mask.sum() == 0


def test_preview_shifts_writes_a_grid(root, tmp_path, monkeypatch):
    from scripts import preview_shifts
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ["2"], "val": ["1", "2"]}))
    out = tmp_path / "grid.png"
    assert preview_shifts.main(["--data", str(root), "--split-file", str(split), "--out", str(out), "--n", "2"]) == 0
    grid = Image.open(out)
    assert grid.width > 13 * W and grid.height > 2 * H     # 13 cột điều kiện, 2 hàng ảnh


def test_shift_can_be_sent_to_dataloader_workers():
    """DataLoader nhiều worker trên Windows (và Python 3.14+ trên Linux) phải pickle hàm shift."""
    import pickle
    shift = pickle.loads(pickle.dumps(make_shift("low_contrast", 2)))
    img = _gray(100)
    assert np.array_equal(shift(img, "1"), apply_shift(img, "1", "low_contrast", 2))


def test_gray_images_get_gray_noise():
    """Magnetic Tile là ảnh xám: nhiễu phải giống nhau trên ba kênh, nếu không ảnh thành ảnh màu."""
    out = apply_shift(_gray(128), "1", "gaussian_noise", 3)
    assert np.array_equal(out[..., 0], out[..., 1]) and np.array_equal(out[..., 0], out[..., 2])


def test_pad_size_can_be_chosen_per_dataset(root):
    ds = KolektorDataset(root / "train", ["1"], pad_size=(640, 416))
    x, y, valid, _ = ds[0]
    assert x.shape == (3, 640, 416) and valid.sum() == H * W
    from src.dataset import encode, read_pair
    assert encode(*read_pair(*ds.pairs["1"]), pad_size=(640, 416))[0].shape == (3, 640, 416)
