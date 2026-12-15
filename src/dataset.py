"""Đọc KolektorSDD2, đệm về 672x256, valid_mask và augmentation hình học.

Thứ tự xử lý một ảnh:
    đọc RGB uint8 -> shift (nếu có) -> lật -> đệm 0 -> xoay, dịch -> chuẩn hoá ImageNet
Shift đứng trước đệm vì nó mô phỏng camera: vùng đệm không phải ảnh chụp nên phải giữ màu đen.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from scripts.prepare_data import list_pairs

PAD_SIZE = (672, 256)  # (H, W): chứa được mọi ảnh và chia hết cho 32
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MAX_ANGLE = 5.0        # độ
MAX_SHIFT = 10         # pixel, theo mỗi trục
SPLIT_FILE = Path(__file__).resolve().parent.parent / "configs" / "split.json"


def read_pair(img_path, gt_path):
    """Trả về ảnh uint8 [h, w, 3] và mask uint8 [h, w] chỉ gồm 0 và 1."""
    img = np.array(Image.open(img_path).convert("RGB"))
    mask = np.array(Image.open(gt_path).convert("L")) > 0
    return img, mask.astype(np.uint8)


def pad_bottom_right(x, size):
    """Đệm 0 ở góc dưới phải. x: [C, h, w] -> [C, H, W]."""
    (h, w), (H, W) = x.shape[-2:], size
    return F.pad(x, (0, W - w, 0, H - h))


def affine_transform(x, angle_deg, shift_yx, mode):
    """Xoay quanh tâm khung rồi dịch `shift_yx` pixel. Chỗ trống điền 0. x: [C, H, W] float.

    `affine_grid` hỏi ngược: mỗi pixel đầu ra lấy từ đâu ở đầu vào, nên dùng phép biến đổi ngược.
    Toạ độ của nó chạy -1..1 trên cả hai trục dù H khác W, nên phải nhân H/W và W/H ở hai
    phần tử chéo. Thiếu hai hệ số này thì phép xoay thành phép kéo méo.
    """
    H, W = x.shape[-2:]
    ty, tx = shift_yx
    cos, sin = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    theta = torch.tensor([[
        [cos, sin * H / W, -(cos * tx + sin * ty) * 2 / W],
        [-sin * W / H, cos, -(-sin * tx + cos * ty) * 2 / H],
    ]])
    grid = F.affine_grid(theta, size=(1, x.shape[0], H, W), align_corners=False)
    return F.grid_sample(x[None], grid, mode=mode, padding_mode="zeros", align_corners=False)[0]


def _uniform(limit) -> float:
    """Số ngẫu nhiên đều trong [-limit, limit], lấy từ RNG của torch để DataLoader tự đặt seed."""
    return (torch.rand(()).item() * 2 - 1) * limit


class KolektorDataset(Dataset):
    """Một phần tử là (x, y, valid, img_id).

    x:      float32 [3, 672, 256], đã chuẩn hoá
    y:      int64   [672, 256], 1 là pixel lỗi
    valid:  uint8   [672, 256], 1 là pixel thật, 0 là vùng đệm
    `shift` là hàm (ảnh uint8 [h, w, 3], img_id) -> ảnh uint8 cùng kích thước.
    """

    def __init__(self, folder, ids, augment=False, shift=None):
        pairs, _ = list_pairs(folder)
        missing = [i for i in ids if i not in pairs]
        if missing:
            raise FileNotFoundError(f"{folder} thiếu {len(missing)} ảnh, ví dụ {missing[:5]}")
        self.ids = list(ids)
        self.pairs = {i: pairs[i] for i in self.ids}
        self.augment = augment
        self.shift = shift

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        img_id = self.ids[index]
        img, mask = read_pair(*self.pairs[img_id])
        if img.shape[0] > PAD_SIZE[0] or img.shape[1] > PAD_SIZE[1]:
            raise ValueError(f"Ảnh {img_id} cỡ {img.shape[:2]} lớn hơn khung {PAD_SIZE}")
        if self.shift is not None:
            img = self.shift(img, img_id)

        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255
        # Gộp mask và valid thành hai kênh để chúng luôn nhận cùng một phép biến đổi.
        labels = torch.stack([torch.from_numpy(mask).float(), torch.ones(mask.shape)])
        if self.augment:
            for axis in (-1, -2):  # lật ngang, lật dọc
                if torch.rand(()) < 0.5:
                    x, labels = x.flip(axis), labels.flip(axis)
        x, labels = pad_bottom_right(x, PAD_SIZE), pad_bottom_right(labels, PAD_SIZE)
        if self.augment:
            angle = _uniform(MAX_ANGLE)
            shift_yx = (_uniform(MAX_SHIFT), _uniform(MAX_SHIFT))
            x = affine_transform(x, angle, shift_yx, "bilinear")
            labels = affine_transform(labels, angle, shift_yx, "nearest")

        y, valid = labels
        x = x * valid  # bỏ phần nội suy tràn ra ngoài ảnh
        mean, std = (torch.tensor(v).view(3, 1, 1) for v in (IMAGENET_MEAN, IMAGENET_STD))
        return (x - mean) / std, y.long(), valid.to(torch.uint8), img_id


def load_split_ids(split, split_file=SPLIT_FILE):
    """ID của "train" hoặc "val" trong configs/split.json."""
    return json.loads(Path(split_file).read_text(encoding="utf-8"))[split]


def make_dataset(root, split, augment=False, shift=None, split_file=SPLIT_FILE):
    """Tạo dataset cho "train", "val" hoặc "test". Train và Val cùng nằm trong thư mục train/."""
    root = Path(root)
    if split in ("train", "val"):
        return KolektorDataset(root / "train", load_split_ids(split, split_file), augment, shift)
    if split == "test":
        return KolektorDataset(root / "test", sorted(list_pairs(root / "test")[0]), augment, shift)
    raise ValueError(f"split phải là train, val hoặc test, không phải {split!r}")
