"""Ghép ảnh Val ở cả 13 điều kiện để xem bằng mắt trước khi khoá mức shift.

    python scripts/preview_shifts.py --out outputs/shifts_preview.png --n 4

Mỗi hàng là một ảnh (ưu tiên ảnh có lỗi), mỗi cột là một điều kiện, viền đỏ là vùng lỗi thật.
Mức nặng phải còn nhìn ra lỗi bằng mắt; nếu không, giảm mức trong SHIFT_PARAMS.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import make_dataset  # noqa: E402
from src.datasets import DATASETS, get_dataset  # noqa: E402
from src.shifts import CONDITIONS, apply_shift  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(DATASETS), default="ksdd2")
    parser.add_argument("--data")
    parser.add_argument("--split-file")
    parser.add_argument("--out")
    parser.add_argument("--n", type=int, default=4)
    cfg = parser.parse_args(argv)

    spec = get_dataset(cfg.dataset)
    cfg.out = cfg.out or str(ROOT / "outputs" / f"shifts_preview_{spec.name}.png")
    ds = make_dataset(cfg.data or spec.data_root, "val", split_file=cfg.split_file or spec.split_file,
                      pad_size=spec.pad_size)
    items = [ds.load(i) for i in range(len(ds))]
    items = sorted(items, key=lambda it: -int(it[1].any()))[:cfg.n]   # ảnh có lỗi trước
    h, w = max(it[0].shape[0] for it in items), max(it[0].shape[1] for it in items)
    gap, header = 6, 18
    sheet = Image.new("RGB", (len(CONDITIONS) * (w + gap), header + len(items) * (h + gap)), "white")
    draw = ImageDraw.Draw(sheet)
    for col, (shift, severity) in enumerate(CONDITIONS):
        draw.text((col * (w + gap) + 2, 2), "clean" if shift == "clean" else f"{shift[:8]} {severity}", fill="black")
        for row, (img, mask, img_id) in enumerate(items):
            tile = Image.fromarray(apply_shift(img, img_id, shift, severity))
            if mask.any():
                ys, xs = np.nonzero(mask)
                ImageDraw.Draw(tile).rectangle([xs.min() - 2, ys.min() - 2, xs.max() + 2, ys.max() + 2], outline="red")
            sheet.paste(tile, (col * (w + gap), header + row * (h + gap)))
    Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(cfg.out)
    print(f"Đã ghi {cfg.out}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
