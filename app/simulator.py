"""Camera giả lập: phát lần lượt ảnh Val hoặc Test, có thể bật một điều kiện shift (sự cố camera)."""
from pathlib import Path

import numpy as np
from PIL import Image

from src.dataset import SPLIT_FILE, make_dataset
from src.shifts import SHIFT_PARAMS, make_shift

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def stream(root, split, shift="clean", severity=0, limit=None, split_file=SPLIT_FILE, params=SHIFT_PARAMS,
           shuffle_seed=None, pad_size=None):
    """Sinh (img_id, ảnh uint8 [h, w, 3], có lỗi 0/1). Nhãn chỉ để minh hoạ: trạm thật không có."""
    ds = make_dataset(root, split, shift=make_shift(shift, severity, params), split_file=split_file, pad_size=pad_size)
    order = np.arange(len(ds))
    if shuffle_seed is not None:
        order = np.random.default_rng(shuffle_seed).permutation(order)
    for i in order[:limit]:
        img, mask, img_id = ds.load(int(i))
        yield img_id, img, int(mask.any())


def folder_images(folder, limit=None):
    """Sinh (tên file, ảnh uint8 [h, w, 3], None) từ một thư mục; bỏ qua file mask *_GT."""
    paths = sorted(p for p in Path(folder).iterdir()
                   if p.suffix.lower() in IMAGE_SUFFIXES and not p.stem.endswith("_GT"))
    for path in paths[:limit]:
        yield path.name, np.array(Image.open(path).convert("RGB")), None
