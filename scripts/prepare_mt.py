"""Chuyển Magnetic Tile Defect (Huang và cộng sự, 2018) về đúng định dạng KolektorSDD2, rồi chia tập.

    git clone https://github.com/abin24/Magnetic-tile-defect-datasets..git data/mt_raw
    python scripts/prepare_mt.py --raw data/mt_raw --out data/MagneticTile --configs configs/mt

Bản gốc: MT_<loại>/Imgs/<tên>.jpg (ảnh xám) và <tên>.png (mask, viền mờ 0..255). Năm loại lỗi và MT_Free.
Ghi ra:
    <out>/train/<id>.png, <id>_GT.png   Train và Val (cách chia ở split.json, như KolektorSDD2)
    <out>/test/<id>.png, <id>_GT.png    Test
    <configs>/split.json, data_report.json, source_ids.json (id -> file gốc)
Bộ gốc không chia sẵn Test. Chia phân tầng theo loại lỗi: 20% Test, rồi 20% phần còn lại làm Val.
Ảnh thuộc nhóm lỗi mà mask trống bị loại (thiếu nhãn: không coi là ảnh sạch được).
"""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.prepare_data import compute_k  # noqa: E402
from src.datasets import get_dataset  # noqa: E402

SPLIT_SEED = 2026
TEST_FRACTION = 0.2
VAL_FRACTION = 0.2
MASK_THRESHOLD = 127
FIRST_ID = 100000


def scan(raw):
    """Danh sách (loại, đường dẫn ảnh, mask 0/1) đã sắp xếp, và danh sách file bị loại."""
    items, ignored = [], []
    for folder in sorted(Path(raw).glob("MT_*")):
        for jpg in sorted((folder / "Imgs").glob("*.jpg")):
            mask = np.array(Image.open(jpg.with_suffix(".png")).convert("L")) > MASK_THRESHOLD
            if folder.name != "MT_Free" and not mask.any():
                ignored.append(f"{folder.name}/Imgs/{jpg.name}")
                continue
            items.append((folder.name, jpg, mask.astype(np.uint8)))
    return items, ignored


def split_groups(kinds, seed=SPLIT_SEED):
    """Chia phân tầng theo loại. kinds: danh sách tên loại theo thứ tự ảnh. Trả về {chỉ số: train/val/test}."""
    rng = np.random.default_rng(seed)
    out = {}
    for kind in sorted(set(kinds)):
        idx = [i for i, k in enumerate(kinds) if k == kind]
        idx = [idx[j] for j in rng.permutation(len(idx))]
        n_test = round(len(idx) * TEST_FRACTION)
        n_val = round((len(idx) - n_test) * VAL_FRACTION)
        for rank, i in enumerate(idx):
            out[i] = "test" if rank < n_test else "val" if rank < n_test + n_val else "train"
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    spec = get_dataset("mt")
    parser.add_argument("--raw", default=str(ROOT / "data" / "mt_raw"))
    parser.add_argument("--out", default=str(spec.data_root))
    parser.add_argument("--configs", default=str(spec.config_dir))
    cfg = parser.parse_args(argv)
    out, configs = Path(cfg.out), Path(cfg.configs)

    items, ignored = scan(cfg.raw)
    too_big = [str(p) for _, p, m in items if m.shape[0] > spec.pad_size[0] or m.shape[1] > spec.pad_size[1]]
    if too_big:
        raise ValueError(f"{len(too_big)} ảnh lớn hơn khung {spec.pad_size}, ví dụ {too_big[:3]}")
    groups = split_groups([k for k, _, _ in items])

    for sub in ("train", "test"):
        if (out / sub).exists():
            shutil.rmtree(out / sub)
        (out / sub).mkdir(parents=True)
    sources, split, hashes = {}, {"train": [], "val": []}, {}
    counts = {s: {"defect": 0, "clean": 0} for s in ("train", "test")}
    areas_train, by_kind = [], {}
    for i, (kind, jpg, mask) in enumerate(items):
        img_id, part = str(FIRST_ID + i), groups[i]
        folder = out / ("test" if part == "test" else "train")
        img = np.array(Image.open(jpg).convert("L"))
        Image.fromarray(img).save(folder / f"{img_id}.png")
        Image.fromarray(mask * 255).save(folder / f"{img_id}_GT.png")
        sources[img_id] = f"{kind}/Imgs/{jpg.name}"
        hashes.setdefault(hashlib.sha256(img.tobytes() + str(img.shape).encode()).hexdigest(), []).append(img_id)
        counts["test" if part == "test" else "train"]["defect" if mask.any() else "clean"] += 1
        by_kind.setdefault(kind, {"train": 0, "val": 0, "test": 0})[part] += 1
        if part == "train":
            areas_train.append(int(mask.sum()))
        if part != "test":
            split[part].append(img_id)

    commit = subprocess.run(["git", "-C", str(cfg.raw), "rev-parse", "HEAD"], capture_output=True, text=True)
    defect_areas = [a for a in areas_train if a > 0]
    report = {
        "source": "https://github.com/abin24/Magnetic-tile-defect-datasets.",
        "source_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "counts": counts, "per_type": by_kind, "ignored_files": ignored,
        "ignored_reason": "ảnh thuộc nhóm lỗi nhưng mask trống hoàn toàn (thiếu nhãn)",
        "duplicates": [v for v in hashes.values() if len(v) > 1],
        "max_size_hw": [max(m.shape[0] for _, _, m in items), max(m.shape[1] for _, _, m in items)],
        "pad_size_hw": list(spec.pad_size), "mask_threshold": MASK_THRESHOLD, "K": compute_k(areas_train),
        "defect_area_percentiles": {str(q): float(np.percentile(defect_areas, q)) for q in (0, 10, 25, 50, 75, 100)},
    }
    configs.mkdir(parents=True, exist_ok=True)
    dump = lambda name, obj: (configs / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n",  # noqa: E731
                                                         encoding="utf-8")
    dump("split.json", {"seed": SPLIT_SEED, "test_fraction": TEST_FRACTION, "val_fraction": VAL_FRACTION,
                        "train": sorted(split["train"]), "val": sorted(split["val"])})
    dump("data_report.json", report)
    dump("source_ids.json", sources)
    print(f"Train+Val: {counts['train']}, Test: {counts['test']}, bỏ {len(ignored)} ảnh mask trống, "
          f"K = {report['K']}, ảnh lớn nhất {report['max_size_hw']}, khung {list(spec.pad_size)}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
