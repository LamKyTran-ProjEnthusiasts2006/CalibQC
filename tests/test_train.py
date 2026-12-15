"""Test cho scripts/train.py trên CPU, với ảnh giả nhỏ và mạng không tải trọng số ImageNet."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from scripts import train
from scripts.runs import train_member
from dataclasses import replace

from src import dataset, datasets
from src.model import CalibUNet


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    """Notebook chạy test này trên máy có GPU, nơi fp16 không cho kết quả lặp lại y hệt."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


@pytest.fixture
def data(tmp_path, monkeypatch):
    """8 ảnh train (4 lỗi), 4 ảnh val (2 lỗi), khung 64x32 để chạy nhanh."""
    rng = np.random.default_rng(0)
    root = tmp_path / "data"
    (root / "train").mkdir(parents=True)
    for i in range(12):
        img = rng.integers(40, 60, (60, 30, 3), dtype=np.uint8)
        mask = np.zeros((60, 30), np.uint8)
        if i % 2 == 0:
            top, left = rng.integers(5, 35), rng.integers(2, 10)
            img[top:top + 16, left:left + 16] = 200
            mask[top:top + 16, left:left + 16] = 255
        Image.fromarray(img).save(root / "train" / f"{i}.png")
        Image.fromarray(mask).save(root / "train" / f"{i}_GT.png")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": [str(i) for i in range(8)], "val": [str(i) for i in range(8, 12)]}))
    monkeypatch.setattr(dataset, "PAD_SIZE", (64, 32))
    monkeypatch.setitem(datasets.DATASETS, "ksdd2", replace(datasets.DATASETS["ksdd2"], data_root=root,
                                                             config_dir=tmp_path, pad_size=(64, 32)))
    return root


def _args(data, out, *extra, method="base", epochs=3):
    args = ["--method", method, "--seed", "1", "--epochs", str(epochs), "--data", str(data), "--out", str(out),
            "--batch-size", "4", "--workers", "0", "--no-pretrained", *extra]
    return args + (["--lambda-max", "0.1"] if method == "edl" else [])


def _log(out):
    with open(out / "log.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _interrupt_at(monkeypatch, epoch):
    """Giả Colab ngắt giữa epoch `epoch`."""
    original = train.train_one_epoch

    def wrapper(*args, **kwargs):
        if kwargs["epoch"] == epoch:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(train, "train_one_epoch", wrapper)
    return lambda: monkeypatch.setattr(train, "train_one_epoch", original)


# ---------- Lịch learning rate và lambda ----------

def test_lr_warms_up_then_decays_to_zero():
    f = [train.lr_factor(s, steps_per_epoch=10, epochs=50) for s in range(500)]
    assert f[0] == pytest.approx(1 / 50)
    assert f[49] == pytest.approx(1.0) and max(f) == pytest.approx(1.0)
    assert f[49 + 225] == pytest.approx(0.5, abs=0.01)   # giữa đoạn cosine
    assert 0 <= f[-1] < 1e-3
    assert all(a < b for a, b in zip(f[:49], f[1:50])) and all(a >= b for a, b in zip(f[50:], f[51:]))


def test_kl_weight_ramps_over_ten_epochs():
    assert [train.kl_weight(e, 0.5) for e in (1, 5, 10, 50)] == pytest.approx([0.05, 0.25, 0.5, 0.5])


# ---------- Một lượt train đầy đủ ----------

@pytest.mark.parametrize("method", ["base", "edl"])
def test_full_run_writes_everything(data, tmp_path, method):
    out = tmp_path / "run"
    assert train.main(_args(data, out, method=method)) == 0
    log = _log(out)
    assert [int(r["epoch"]) for r in log] == [1, 2, 3]
    assert list(log[0])[:2] == ["epoch", "val_auprc"]

    done = json.loads((out / "done.json").read_text(encoding="utf-8"))
    scores = [float(r["val_auprc"]) for r in log]
    assert done["best_epoch"] == 1 + scores.index(max(scores))
    assert done["config"]["method"] == method and done["config"]["seed"] == 1
    assert {"git_commit", "torch", "device"} <= set(done)

    CalibUNet(pretrained=False).load_state_dict(torch.load(out / "best_weights.pt", weights_only=True))
    assert not list(out.glob("*.tmp"))
    assert (out / "last.pt").stat().st_size < 1e6        # đã xong thì không giữ optimizer 300 MB


def test_same_seed_gives_both_methods_the_same_start(data, tmp_path):
    """Baseline và EDL cùng seed phải khác nhau đúng ở hàm loss."""
    weights = {}
    for method in ("base", "edl"):
        cfg = train.parse_args(_args(data, tmp_path / method, method=method))
        weights[method] = train.build_training(cfg, torch.device("cpu"), steps_per_epoch=2)[0].state_dict()
    assert all(torch.equal(weights["base"][k], weights["edl"][k]) for k in weights["base"])


# ---------- Ngắt và chạy tiếp ----------

def test_resumed_run_equals_uninterrupted_run(data, tmp_path, monkeypatch):
    whole, broken = tmp_path / "whole", tmp_path / "broken"
    assert train.main(_args(data, whole)) == 0

    restore = _interrupt_at(monkeypatch, epoch=3)
    with pytest.raises(KeyboardInterrupt):
        train.main(_args(data, broken, "--resume"))
    restore()
    assert len(_log(broken)) == 2 and not (broken / "done.json").exists()
    assert train.main(_args(data, broken, "--resume")) == 0

    for a, b in zip(_log(whole), _log(broken), strict=True):
        assert a["lr"] == b["lr"]
        assert float(a["train_loss"]) == pytest.approx(float(b["train_loss"]), rel=1e-4)
        assert float(a["val_auprc"]) == pytest.approx(float(b["val_auprc"]), rel=1e-4)


def test_resume_repairs_files_copied_at_different_times(data, tmp_path, monkeypatch):
    """runs.py chép từng file một, nên log.csv và best_weights.pt có thể lệch với last.pt."""
    out = tmp_path / "run"
    restore = _interrupt_at(monkeypatch, epoch=3)
    with pytest.raises(KeyboardInterrupt):
        train.main(_args(data, out, "--resume"))
    restore()
    expected = torch.load(out / "best_weights.pt", weights_only=True)
    (out / "best_weights.pt").write_bytes(b"stale")
    with open(out / "log.csv", "a", encoding="utf-8") as f:
        f.write("3,0.99\n4,0.99\n")
    _interrupt_at(monkeypatch, epoch=3)
    with pytest.raises(KeyboardInterrupt):
        train.main(_args(data, out, "--resume"))
    assert [r["epoch"] for r in _log(out)] == ["1", "2"]
    repaired = torch.load(out / "best_weights.pt", weights_only=True)
    assert all(torch.equal(expected[k], repaired[k]) for k in expected)


def test_resume_refuses_a_different_configuration(data, tmp_path, monkeypatch):
    out = tmp_path / "run"
    _interrupt_at(monkeypatch, epoch=2)
    with pytest.raises(KeyboardInterrupt):
        train.main(_args(data, out, "--resume"))
    with pytest.raises(SystemExit, match="epochs"):
        train.main(_args(data, out, "--resume", epochs=5))


def test_existing_run_is_not_overwritten_without_resume(data, tmp_path, monkeypatch):
    out = tmp_path / "run"
    _interrupt_at(monkeypatch, epoch=2)
    with pytest.raises(KeyboardInterrupt):
        train.main(_args(data, out))
    with pytest.raises(SystemExit, match="--resume"):
        train.main(_args(data, out))


def test_finished_run_is_left_alone(data, tmp_path):
    out = tmp_path / "run"
    train.main(_args(data, out, epochs=1))
    before = {p.name: p.stat().st_mtime_ns for p in out.iterdir()}
    assert train.main(_args(data, out, "--resume", epochs=1)) == 0
    assert {p.name: p.stat().st_mtime_ns for p in out.iterdir()} == before


def test_runs_script_can_drive_the_real_train_script(data, tmp_path):
    """runs.py và train.py do hai người viết: kiểm cờ lệnh và các file trao đổi khớp nhau."""
    wrapper = tmp_path / "small_train.py"   # chỉ đổi sang khung nhỏ, còn lại là train.py thật
    wrapper.write_text(f"""
import sys; sys.path.insert(0, {str(Path(train.ROOT))!r})
from pathlib import Path
from dataclasses import replace
from scripts import train
from src import dataset, datasets
dataset.PAD_SIZE = (64, 32)
datasets.DATASETS["ksdd2"] = replace(datasets.DATASETS["ksdd2"], config_dir=Path({str(tmp_path)!r}), pad_size=(64, 32))
raise SystemExit(train.main(sys.argv[1:] + ["--no-pretrained", "--workers", "0", "--batch-size", "4"]))
""", encoding="utf-8")
    cfg = {"lambda_max": 0.1, "pilot_lambdas": [0.1], "epochs": 1, "owners": {"B": [2]}}
    names = train_member("B", cfg, tmp_path / "l", tmp_path / "s", data, [sys.executable, str(wrapper)])
    assert names == ["base_seed2", "edl_lam0.1_seed2"]
    for name in names:
        assert {p.name for p in (tmp_path / "s" / name).iterdir()} == {
            "best_weights.pt", "done.json", "last.pt", "log.csv"}


# ---------- Lỗi phải lộ ra ----------

def test_edl_needs_lambda(data, tmp_path):
    with pytest.raises(SystemExit):
        train.main(["--method", "edl", "--data", str(data), "--out", str(tmp_path / "r")])


def test_nan_loss_stops_training(data, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "compute_loss", lambda cfg, logits, y, valid, epoch: logits.sum() * float("nan"))
    with pytest.raises(RuntimeError, match="epoch 1"):
        train.main(_args(data, tmp_path / "r"))
    assert not (tmp_path / "r" / "best_weights.pt").exists()


# ---------- Học thuộc và benchmark ----------

@pytest.mark.parametrize("method", ["base", "edl"])
def test_model_can_memorize_a_few_images(data, tmp_path, method):
    assert train.main(["--method", method, "--data", str(data), "--out", str(tmp_path / "o"),
                       "--overfit", "2", "--workers", "0", "--no-pretrained"]) == 0


def test_overfit_reports_failure(data, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "OVERFIT_STEPS", 1)
    assert train.main(["--method", "base", "--data", str(data), "--out", str(tmp_path / "o"),
                       "--overfit", "2", "--workers", "0", "--no-pretrained"]) == 1


def test_benchmark_reports_speed(data, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train, "BENCHMARK_STEPS", 2)
    assert train.main(["--method", "base", "--data", str(data), "--out", str(tmp_path / "b"), "--benchmark",
                       "--batch-size", "2", "--workers", "0", "--no-pretrained"]) == 0
    report = json.loads((tmp_path / "b" / "benchmark.json").read_text(encoding="utf-8"))
    assert all(report[k] > 0 for k in ("loader_img_s", "train_img_s", "softmax_img_s", "mc_dropout_img_s"))
    assert "ảnh/giây" in capsys.readouterr().out


def test_dataset_flag_selects_frame_split_and_folder():
    cfg = train.parse_args(["--method", "base", "--dataset", "mt", "--out", "x"])
    assert cfg.spec.pad_size == (416, 640) and cfg.data.endswith("MagneticTile")
    assert cfg.spec.split_file.parent.name == "mt"
