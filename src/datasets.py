"""Hai bộ dữ liệu của đề tài và mọi thứ khác nhau giữa chúng: thư mục ảnh, file cấu hình, khung đệm.

Mọi script nhận `--dataset ksdd2` (mặc định) hoặc `--dataset mt`. Pipeline giống hệt nhau cho cả hai.
"""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    title: str
    data_root: Path     # có train/ và test/, mỗi ảnh <số>.png đi với <số>_GT.png
    config_dir: Path    # split.json, data_report.json, locked_params.json
    pad_size: tuple     # (H, W), chia hết cho 32 vì ResNet-34 thu nhỏ 32 lần

    @property
    def split_file(self):
        return self.config_dir / "split.json"

    @property
    def report_file(self):
        return self.config_dir / "data_report.json"

    @property
    def locked_file(self):
        return self.config_dir / "locked_params.json"


DATASETS = {
    # Ảnh màu, cao 597-665, rộng 184-241.
    "ksdd2": DatasetSpec("ksdd2", "KolektorSDD2", ROOT / "data" / "KolektorSDD2", ROOT / "configs", (672, 256)),
    # Ảnh xám, cao 222-403, rộng 103-632 (đo ngày 16/12/2026).
    "mt": DatasetSpec("mt", "Magnetic Tile", ROOT / "data" / "MagneticTile", ROOT / "configs" / "mt", (416, 640)),
}


def get_dataset(name) -> DatasetSpec:
    if name not in DATASETS:
        raise SystemExit(f"Bộ dữ liệu không hợp lệ: {name!r}. Chọn một trong {list(DATASETS)}")
    return DATASETS[name]
