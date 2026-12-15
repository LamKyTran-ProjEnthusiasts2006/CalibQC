"""Test cho scripts/fetch_data.py với file zip giả."""
import hashlib
import zipfile

import pytest

from scripts import fetch_data
from scripts.fetch_data import extract_images, main


@pytest.fixture
def fake_zip(tmp_path, monkeypatch):
    path = tmp_path / "KolektorSDD2.zip"
    with zipfile.ZipFile(path, "w") as z:
        for name in ("train/1.png", "train/1_GT.png", "test/2.png", "test/2_GT.png",
                     "train/1 (copy).png", "split_weakly_0.pyb", "../evil.png"):
            z.writestr(name, name)
    monkeypatch.setattr(fetch_data, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(fetch_data, "N_FILES", {"train": 2, "test": 2})
    return path


def test_extract_takes_only_numbered_images(fake_zip, tmp_path):
    extract_images(fake_zip, tmp_path / "out")
    files = sorted(p.relative_to(tmp_path / "out").as_posix() for p in (tmp_path / "out").rglob("*.*"))
    assert files == ["test/2.png", "test/2_GT.png", "train/1.png", "train/1_GT.png"]
    assert not (tmp_path / "evil.png").exists()


def test_main_uses_given_zip_and_skips_when_data_is_complete(fake_zip, tmp_path, monkeypatch):
    def no_network(*_):
        raise AssertionError("không được tải khi đã có zip")
    monkeypatch.setattr(fetch_data, "download", no_network)
    root = tmp_path / "data" / "KolektorSDD2"
    assert main(["--root", str(root), "--zip", str(tmp_path / "missing.zip"), str(fake_zip)]) == 0
    fake_zip.unlink()
    assert main(["--root", str(root)]) == 0  # đã đủ ảnh, không cần zip nữa


def test_main_rejects_corrupted_zip(fake_zip, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_data, "SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="SHA-256"):
        main(["--root", str(tmp_path / "d"), "--zip", str(fake_zip)])
