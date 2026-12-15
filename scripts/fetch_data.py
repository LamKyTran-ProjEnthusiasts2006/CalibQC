"""Lấy KolektorSDD2 về máy: dùng zip có sẵn, nếu không có thì tải từ ViCoS (853 MB).

    python scripts/fetch_data.py --root data/KolektorSDD2 --zip data/KolektorSDD2.zip

Chạy lại khi đã đủ ảnh thì không làm gì. Giấy phép dữ liệu: CC BY-NC-SA 4.0.
"""
import argparse
import hashlib
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://go.vicos.si/kolektorsdd2"
SHA256 = "edcdb486809b24f1d17b785e30c52fafc5999554dd5fe18ddf77b61ceb6f36a8"
N_FILES = {"train": 2 * 2331, "test": 2 * 1004}  # mỗi ảnh có thêm một mask
IMAGE_NAME = re.compile(r"(train|test)/\d+(_GT)?\.png")


def is_complete(root) -> bool:
    return all(len(list((Path(root) / s).glob("*.png"))) >= n for s, n in N_FILES.items())


def download(url, dest):
    """Tải vào file tạm rồi mới đổi tên, để lần tải dở không bị nhầm là file hoàn chỉnh."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as f:
        shutil.copyfileobj(response, f, 1 << 20)
    part.replace(dest)


def sha256_of(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def extract_images(zip_path, root):
    """Chỉ giải nén `<số>.png` và `<số>_GT.png`; bỏ bản sao `(copy)` và file .pyb."""
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if IMAGE_NAME.fullmatch(name):
                z.extract(name, root)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/KolektorSDD2")
    parser.add_argument("--zip", nargs="*", default=[], help="các nơi có thể đã có sẵn file zip")
    args = parser.parse_args(argv)
    root = Path(args.root)

    if is_complete(root):
        print(f"Đã đủ ảnh ở {root}")
        return 0
    zip_path = next((Path(p) for p in args.zip if Path(p).is_file()), None)
    if zip_path is None:
        zip_path = root.parent / "KolektorSDD2.zip"
        print(f"Không thấy zip có sẵn, tải từ {URL}")
        download(URL, zip_path)
    print(f"Kiểm {zip_path}")
    if sha256_of(zip_path) != SHA256:
        raise SystemExit(f"SHA-256 của {zip_path} không khớp. Xoá file này rồi chạy lại.")
    extract_images(zip_path, root)
    if not is_complete(root):
        raise SystemExit(f"Giải nén xong nhưng {root} vẫn thiếu ảnh")
    print(f"Xong: ảnh nằm ở {root}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
