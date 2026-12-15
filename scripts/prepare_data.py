"""Ngày 1: kiểm dữ liệu KolektorSDD2, chia Train/Val, tính K.

    python scripts/prepare_data.py --root data/KolektorSDD2 --preview outputs/preview.png

Thư mục --root phải có train/ và test/. Mỗi ảnh `<id>.png` đi với mask `<id>_GT.png`.
Ghi ra configs/split.json và configs/data_report.json.
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

EXPECTED = {"train": (246, 2085), "test": (110, 894)}  # (ảnh lỗi, ảnh sạch)
SPLIT_SEED = 2026
VAL_FRACTION = 0.2
K_PERCENTILE = 25
PREVIEW_PAIRS = 20


def list_pairs(folder):
    """Trả về ({id: (ảnh, mask)}, [tên file bị bỏ qua]).

    Chỉ nhận tên đúng dạng `<số>.png`. File zip gốc có lẫn `10301 (copy).png`;
    nhận cả bản sao thì cùng một ảnh có thể nằm ở cả Train lẫn Val.
    """
    folder = Path(folder)
    names = sorted(p.name for p in folder.iterdir() if p.is_file())
    ids = [m.group(1) for n in names if (m := re.fullmatch(r"(\d+)\.png", n))]
    pairs = {i: (folder / f"{i}.png", folder / f"{i}_GT.png") for i in ids}
    missing = [i for i, (_, gt) in pairs.items() if not gt.exists()]
    if missing:
        raise FileNotFoundError(f"Thiếu mask cho ảnh: {missing[:5]}")
    used = {p.name for pair in pairs.values() for p in pair}
    return pairs, [n for n in names if n not in used]


def scan_folder(folder):
    """Đọc mọi cặp ảnh và mask. Trả về ({id: thông tin}, [tên file bị bỏ qua])."""
    pairs, ignored = list_pairs(folder)
    records = {}
    for img_id, (img_path, gt_path) in pairs.items():
        img = np.asarray(Image.open(img_path).convert("RGB"))
        gt = np.asarray(Image.open(gt_path).convert("L"))
        if img.shape[:2] != gt.shape:
            raise ValueError(f"Ảnh {img_id}: kích thước ảnh {img.shape[:2]} khác mask {gt.shape}")
        records[img_id] = {
            "height": img.shape[0],
            "width": img.shape[1],
            "area": int((gt > 0).sum()),
            "mask_values": np.unique(gt).tolist(),
            # Băm nội dung pixel, không băm file, vì cùng một ảnh có thể được nén khác nhau.
            "hash": hashlib.sha256(str(img.shape).encode() + img.tobytes()).hexdigest(),
        }
    return records, ignored


def find_duplicates(records_by_split):
    """Các nhóm ảnh giống hệt nhau từng pixel, dạng [['test/9', 'train/1'], ...]."""
    groups = {}
    for split, records in records_by_split.items():
        for img_id, rec in records.items():
            groups.setdefault(rec["hash"], []).append(f"{split}/{img_id}")
    return sorted(sorted(g) for g in groups.values() if len(g) > 1)


def stratified_split(labels, val_fraction=VAL_FRACTION, seed=SPLIT_SEED):
    """Chia ID thành (train, val), giữ tỷ lệ ảnh lỗi. `labels`: {id: có lỗi hay không}."""
    rng = np.random.default_rng(seed)
    train, val = [], []
    for has_defect in (True, False):
        ids = sorted(i for i, label in labels.items() if label == has_defect)
        ids = [ids[j] for j in rng.permutation(len(ids))]
        n_val = round(len(ids) * val_fraction)
        val += ids[:n_val]
        train += ids[n_val:]
    return sorted(train), sorted(val)


def compute_k(areas, percentile=K_PERCENTILE):
    """K là phân vị 25 của diện tích lỗi, chỉ tính trên ảnh có lỗi."""
    areas = [a for a in areas if a > 0]
    if not areas:
        raise ValueError("Không có ảnh lỗi nào để tính K")
    return int(round(np.percentile(areas, percentile)))


def recommended_pad(max_height, max_width, multiple=32):
    """Khung đệm nhỏ nhất chứa mọi ảnh và chia hết cho 32 (ResNet-34 thu nhỏ 32 lần)."""
    return tuple(math.ceil(x / multiple) * multiple for x in (max_height, max_width))


def save_preview(folder, records, path, n=PREVIEW_PAIRS):
    """Ghép n cặp ảnh và mask cạnh nhau để xem bằng mắt: nửa có lỗi, nửa sạch."""
    rng = np.random.default_rng(SPLIT_SEED)
    chosen = []
    for has_defect, count in ((True, n - n // 2), (False, n // 2)):
        ids = sorted(i for i, r in records.items() if (r["area"] > 0) == has_defect)
        chosen += [ids[j] for j in rng.permutation(len(ids))[:count]]
    tiles = []
    for img_id in chosen:
        img = Image.open(Path(folder) / f"{img_id}.png").convert("RGB")
        gt = Image.open(Path(folder) / f"{img_id}_GT.png").convert("L").point(lambda v: 255 * (v > 0))
        tile = Image.new("RGB", (img.width * 2 + 4, img.height), "red")
        tile.paste(img, (0, 0))
        tile.paste(gt, (img.width + 4, 0))
        tiles.append(tile)
    cols = min(10, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    w, h = max(t.width for t in tiles) + 10, max(t.height for t in tiles) + 10
    sheet = Image.new("RGB", (w * cols, h * rows), "white")
    for k, tile in enumerate(tiles):
        sheet.paste(tile, (k % cols * w, k // cols * h))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return chosen


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/KolektorSDD2")
    parser.add_argument("--out", default="configs")
    parser.add_argument("--preview", help="lưu ảnh ghép 20 cặp ảnh và mask vào đường dẫn này")
    args = parser.parse_args(argv)
    root, out = Path(args.root), Path(args.out)

    records, ignored, counts = {}, {}, {}
    for split in ("train", "test"):
        records[split], ignored[split] = scan_folder(root / split)
        n_defect = sum(r["area"] > 0 for r in records[split].values())
        counts[split] = (n_defect, len(records[split]) - n_defect)
        print(f"{split}: {counts[split][0]} ảnh lỗi, {counts[split][1]} ảnh sạch, bỏ qua {ignored[split]}")

    if counts != EXPECTED:
        print(f"MỐC 1 KHÔNG ĐẠT: cần {EXPECTED}. Không ghi split.json.")
        return 1

    everything = [r for recs in records.values() for r in recs.values()]
    max_h, max_w = max(r["height"] for r in everything), max(r["width"] for r in everything)
    train, val = stratified_split({i: r["area"] > 0 for i, r in records["train"].items()})
    duplicates = find_duplicates(records)
    areas = [records["train"][i]["area"] for i in train]
    report = {
        "counts": {s: {"defect": c[0], "clean": c[1]} for s, c in counts.items()},
        "ignored_files": ignored,
        "duplicates": duplicates,
        "max_size_hw": [max_h, max_w],
        "pad_size_hw": list(recommended_pad(max_h, max_w)),
        "mask_values": sorted({v for r in everything for v in r["mask_values"]}),
        "K": compute_k(areas),
        "defect_area_percentiles": {
            str(q): float(np.percentile([a for a in areas if a > 0], q)) for q in (0, 10, 25, 50, 75, 100)
        },
    }
    _write_json(out / "split.json", {"seed": SPLIT_SEED, "val_fraction": VAL_FRACTION, "train": train, "val": val})
    _write_json(out / "data_report.json", report)
    if args.preview:
        print("Ảnh trong bản xem thử:", save_preview(root / "train", records["train"], args.preview))

    print(f"Train {len(train)}, Val {len(val)}, K = {report['K']}, "
          f"ảnh lớn nhất {max_h}x{max_w}, khung đệm {report['pad_size_hw']}")
    if duplicates:
        print(f"CẢNH BÁO: {len(duplicates)} nhóm ảnh trùng hệt, xem data_report.json: {duplicates[:5]}")
    print("MỐC 1 ĐẠT: số ảnh khớp.")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # để in được tiếng Việt khi ghi log ra file trên Windows
    raise SystemExit(main())
