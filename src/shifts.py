"""12 điều kiện dịch chuyển phân phối: 4 loại sự cố camera x 3 mức.

Áp lên ảnh gốc uint8 [h, w, 3] trước khi đệm, rồi cắt về 0..255.
Mỗi ảnh có seed riêng theo (img_id, loại), nên chạy lại cho đúng ảnh cũ. Seed không gồm mức:
ba mức của cùng một ảnh có cùng vị trí đốm chói, cùng hướng rung, cùng mẫu nhiễu, chỉ khác cường độ.
Nếu seed gồm cả mức, đốm chói mức nặng có thể rơi ra mép ảnh và nhẹ hơn mức nhẹ.
Mức shift là điểm khởi đầu, chỉnh trên Val và khoá ở Mốc 3 (`shift_params`).
"""
import math
import zlib

import numpy as np
import torch
import torch.nn.functional as F

SHIFT_PARAMS = {
    "gaussian_noise": [5, 10, 20],                          # độ lệch chuẩn, thang 0..255
    "motion_blur": [5, 9, 15],                              # độ dài vệt mờ, pixel
    "low_contrast": [[0.8, -10], [0.6, -20], [0.4, -30]],   # hệ số tương phản, độ sáng cộng thêm
    "specular_glare": [60, 120, 180],                       # độ sáng cộng thêm ở tâm đốm
}
GLARE_SIGMA = 40.0  # bán kính đốm chói, pixel
CONDITIONS = [("clean", 0)] + [(t, s) for t in SHIFT_PARAMS for s in (1, 2, 3)]


def shift_seed(img_id, shift_type) -> int:
    return zlib.crc32(f"{img_id}_{shift_type}".encode("utf-8")) & 0xFFFFFFFF


def _gaussian_noise(img, sigma, rng):
    """Nhiễu độc lập theo kênh cho ảnh màu; ảnh xám (ba kênh bằng nhau) nhận cùng một nhiễu để vẫn là ảnh xám."""
    if (img[..., 0] == img[..., 1]).all() and (img[..., 1] == img[..., 2]).all():
        return img + rng.normal(0.0, sigma, img.shape[:2])[..., None]
    return img + rng.normal(0.0, sigma, img.shape)


def _motion_blur(img, length, rng):
    """Vệt mờ thẳng dài `length` pixel theo một hướng ngẫu nhiên, như camera rung."""
    if length <= 1:
        return img
    angle = rng.uniform(0, math.pi)
    size = length if length % 2 else length + 1
    kernel = np.zeros((size, size))
    c = size // 2
    for t in np.linspace(-(length - 1) / 2, (length - 1) / 2, 4 * length):
        kernel[int(round(c + t * math.sin(angle))), int(round(c + t * math.cos(angle)))] = 1
    kernel /= kernel.sum()
    x = torch.from_numpy(img).permute(2, 0, 1)[:, None]                 # [3, 1, h, w]
    x = F.pad(x, (c, c, c, c), mode="replicate")                         # mép ảnh không bị tối đi
    out = F.conv2d(x, torch.from_numpy(kernel)[None, None])
    return out[:, 0].permute(1, 2, 0).numpy()


def _low_contrast(img, params, rng):
    """Co độ tương phản quanh độ sáng trung bình rồi làm tối, như thiếu sáng."""
    factor, offset = params
    mean = img.mean()
    return mean + factor * (img - mean) + offset


def _specular_glare(img, peak, rng):
    """Cộng một đốm sáng Gauss ở vị trí ngẫu nhiên, như phản xạ đèn trên bề mặt kim loại."""
    h, w = img.shape[:2]
    cy, cx = rng.uniform(0, h), rng.uniform(0, w)
    yy, xx = np.mgrid[0:h, 0:w]
    spot = peak * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * GLARE_SIGMA**2))
    return img + spot[..., None]


_SHIFTS = {"gaussian_noise": _gaussian_noise, "motion_blur": _motion_blur,
           "low_contrast": _low_contrast, "specular_glare": _specular_glare}


def apply_shift(img, img_id, shift_type, severity, params=SHIFT_PARAMS):
    """img uint8 [h, w, 3] -> uint8 cùng kích thước. severity là 1, 2 hoặc 3."""
    if shift_type == "clean":
        return img
    rng = np.random.default_rng(shift_seed(img_id, shift_type))
    out = _SHIFTS[shift_type](img.astype(np.float64), params[shift_type][severity - 1], rng)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


class Shift:
    """Gọi được như hàm (ảnh, img_id) -> ảnh. Là lớp, không phải lambda, để DataLoader pickle được khi chạy nhiều worker."""

    def __init__(self, shift_type, severity, params=SHIFT_PARAMS):
        self.shift_type, self.severity, self.params = shift_type, severity, params

    def __call__(self, img, img_id):
        return apply_shift(img, img_id, self.shift_type, self.severity, self.params)


def make_shift(shift_type, severity, params=SHIFT_PARAMS):
    """Hàm shift cho `KolektorDataset(shift=...)`. Ảnh sạch thì trả về None."""
    if shift_type == "clean":
        return None
    return Shift(shift_type, severity, params)
