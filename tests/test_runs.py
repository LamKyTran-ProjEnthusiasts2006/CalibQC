"""Test cho scripts/runs.py. `train.py` được thay bằng một chương trình giả."""
import json
import sys

import pytest

from scripts.runs import TrainError, epochs_done, list_runs, main, sync_dir, train_member

CFG = {"lambda_max": None, "pilot_lambdas": [0.1, 1.0], "epochs": 3, "owners": {"A": [0, 1], "B": [2, 3, 4]}}


def _make_run(folder, epochs, done=False, content="x"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "log.csv").write_text("epoch,val_auprc\n" + "".join(f"{e},0.5\n" for e in range(1, epochs + 1)))
    (folder / "last.pt").write_text(content)
    if done:
        (folder / "done.json").write_text("{}")


# ---------- danh sách lượt train ----------

def test_run_list_before_lambda_is_chosen():
    runs = {r.name: r for r in list_runs(CFG)}
    assert {n for n, r in runs.items() if r.owner == "A"} == {
        "base_seed0", "base_seed1", "edl_lam0.1_seed0", "edl_lam1.0_seed0", "edl_seed1"}
    assert runs["edl_lam0.1_seed0"].ready
    assert not runs["edl_seed1"].ready  # chưa chọn lambda_max


def test_run_list_after_lambda_is_chosen():
    runs = list_runs({**CFG, "lambda_max": 0.1})
    assert all(r.ready for r in runs)
    final = [r for r in runs if r.method == "base" or r.lam == 0.1]
    assert sorted((r.method, r.seed) for r in final) == sorted((m, s) for m in ("base", "edl") for s in range(5))


def test_every_member_trains_both_methods():
    """Nếu mỗi người train một phương pháp thì khác biệt GPU lẫn vào khác biệt phương pháp."""
    runs = list_runs({**CFG, "lambda_max": 0.1})
    for member in ("A", "B"):
        assert {r.method for r in runs if r.owner == member} == {"base", "edl"}


def test_committed_config_is_valid():
    cfg = json.loads(open("configs/runs.json", encoding="utf-8").read())
    assert sorted(s for seeds in cfg["owners"].values() for s in seeds) == [0, 1, 2, 3, 4]
    assert len(list_runs(cfg)) >= 10


# ---------- đồng bộ ----------

def test_sync_copies_new_and_changed_files_only(tmp_path):
    _make_run(tmp_path / "a", 1)
    assert sorted(sync_dir(tmp_path / "a", tmp_path / "b")) == ["last.pt", "log.csv"]
    assert sync_dir(tmp_path / "a", tmp_path / "b") == []
    (tmp_path / "a" / "last.pt").write_text("new content")
    assert sync_dir(tmp_path / "a", tmp_path / "b") == ["last.pt"]
    assert not list((tmp_path / "b").glob("*.tmp"))


def test_epochs_done(tmp_path):
    assert epochs_done(tmp_path / "none") == 0
    _make_run(tmp_path / "r", 2)
    assert epochs_done(tmp_path / "r") == 2


# ---------- train ----------

FAKE_TRAIN = """
import csv, json, pathlib, sys
a = sys.argv; out = pathlib.Path(a[a.index('--out') + 1]); out.mkdir(parents=True, exist_ok=True)
assert '--resume' in a
log = out / 'log.csv'
start = len(log.read_text().splitlines()) - 1 if log.exists() else 0
with log.open('a') as f:
    if start == 0: f.write('epoch,val_auprc\\n')
    for e in range(start + 1, 4): f.write(f'{e},0.5\\n')
(out / 'start.txt').write_text(str(start)); (out / 'best_weights.pt').write_text('w'); (out / 'last.pt').write_text('l')
(out / 'args.json').write_text(json.dumps(a[1:])); (out / 'done.json').write_text('{}')
"""


@pytest.fixture
def fake_train(tmp_path):
    path = tmp_path / "fake_train.py"
    path.write_text(FAKE_TRAIN)
    return [sys.executable, str(path)]


def test_member_trains_only_own_ready_runs_and_shares_them(tmp_path, fake_train):
    local, shared = tmp_path / "local", tmp_path / "shared"
    trained = train_member("B", CFG, local, shared, data="D", train_cmd=fake_train)
    assert trained == ["base_seed2", "base_seed3", "base_seed4"]  # EDL còn chờ lambda_max
    assert (shared / "base_seed2" / "best_weights.pt").exists()
    assert train_member("B", CFG, local, shared, data="D", train_cmd=fake_train) == []


def test_training_resumes_from_shared_copy(tmp_path, fake_train):
    """Colab ngắt: ổ local mất, bản trên Drive còn 2 epoch."""
    local, shared = tmp_path / "local", tmp_path / "shared"
    _make_run(shared / "base_seed2", 2)
    train_member("B", CFG, local, shared, data="D", train_cmd=fake_train)
    assert (local / "base_seed2" / "start.txt").read_text() == "2"


def test_lambda_is_passed_to_edl_runs(tmp_path, fake_train):
    cfg = {**CFG, "lambda_max": 1.0}
    train_member("B", cfg, tmp_path / "l", tmp_path / "s", data="D", train_cmd=fake_train)
    args = json.loads((tmp_path / "l" / "edl_lam1.0_seed2" / "args.json").read_text())
    assert args[args.index("--lambda-max") + 1] == "1.0"
    base = json.loads((tmp_path / "l" / "base_seed2" / "args.json").read_text())
    assert "--lambda-max" not in base


def test_train_script_that_does_nothing_is_an_error(tmp_path):
    with pytest.raises(TrainError, match="done.json"):
        train_member("B", CFG, tmp_path / "l", tmp_path / "s", data="D", train_cmd=[sys.executable, "-c", "pass"])


def test_crashed_training_still_saves_progress(tmp_path):
    crash = [sys.executable, "-c", "import sys,pathlib as p; a=sys.argv; o=p.Path(a[a.index('--out')+1]); "
             "o.mkdir(parents=True); (o/'last.pt').write_text('l'); sys.exit(3)"]
    with pytest.raises(TrainError, match="mã lỗi 3"):
        train_member("B", CFG, tmp_path / "l", tmp_path / "s", data="D", train_cmd=crash)
    assert (tmp_path / "s" / "base_seed2" / "last.pt").exists()


def test_status_command_shows_progress(tmp_path, capsys):
    _make_run(tmp_path / "shared" / "base_seed2", 3, done=True)
    _make_run(tmp_path / "shared" / "base_seed0", 2)
    assert main(["status", "--runs-dir", str(tmp_path / "l"), "--shared-dir", str(tmp_path / "shared")]) == 0
    lines = {l.split()[0]: l for l in capsys.readouterr().out.splitlines() if l.startswith(("base", "edl"))}
    assert "xong" in lines["base_seed2"]
    assert "đang dở" in lines["base_seed0"] and "2/" in lines["base_seed0"]
    assert "chưa chạy" in lines["base_seed1"]


def test_second_dataset_reuses_lambda_and_skips_pilots():
    """Magnetic Tile dùng lại lambda_max đã chọn trên KolektorSDD2, không chạy lượt thử lambda."""
    from scripts.runs import list_runs
    waiting = list_runs(CFG, dataset="mt")
    assert not any("lam" in r.name for r in waiting)
    assert sum(r.ready for r in waiting) == 5            # chỉ Baseline sẵn sàng
    ready = list_runs({**CFG, "lambda_max": 0.1}, dataset="mt")
    assert sorted(r.name for r in ready if r.method == "edl") == [f"edl_lam0.1_seed{s}" for s in range(5)]


def test_dataset_is_passed_to_train_script(tmp_path, fake_train):
    train_member("B", CFG, tmp_path / "l", tmp_path / "s", data="D", train_cmd=fake_train, dataset="mt")
    args = json.loads((tmp_path / "l" / "base_seed2" / "args.json").read_text())
    assert args[args.index("--dataset") + 1] == "mt"


def test_status_shows_best_scores_to_choose_lambda(tmp_path, capsys):
    """Chọn lambda_max bằng cách nhìn AUPRC Val tốt nhất của hai lượt thử EDL seed 0."""
    for name, auprc in (("edl_lam0.1_seed0", 0.61), ("edl_lam1.0_seed0", 0.42)):
        _make_run(tmp_path / "shared" / name, 3, done=True)
        (tmp_path / "shared" / name / "done.json").write_text(
            json.dumps({"best_epoch": 2, "best_val_auprc": auprc, "best_val_image_ap": 0.9}))
    main(["status", "--runs-dir", str(tmp_path / "l"), "--shared-dir", str(tmp_path / "shared")])
    out = capsys.readouterr().out
    lines = {l.split()[0]: l for l in out.splitlines() if l.startswith(("base", "edl"))}
    assert "0.610" in lines["edl_lam0.1_seed0"] and "0.420" in lines["edl_lam1.0_seed0"]
    assert "AUPRC" in out


def test_status_shows_best_scores_to_choose_lambda(tmp_path, capsys, monkeypatch):
    """Chọn lambda_max bằng cách so AUPRC Val tốt nhất của hai lượt thử EDL seed 0."""
    from scripts import runs
    config = tmp_path / "runs.json"
    config.write_text(json.dumps(CFG))                    # lambda_max chưa điền, độc lập với file thật
    monkeypatch.setattr(runs, "CONFIG", config)
    for name, auprc in (("edl_lam0.1_seed0", 0.61), ("edl_lam1.0_seed0", 0.42)):
        _make_run(tmp_path / "shared" / name, 3, done=True)
        (tmp_path / "shared" / name / "done.json").write_text(
            json.dumps({"best_epoch": 2, "best_val_auprc": auprc, "best_val_image_ap": 0.9}))
    main(["status", "--runs-dir", str(tmp_path / "l"), "--shared-dir", str(tmp_path / "shared")])
    out = capsys.readouterr().out
    line = next(l for l in out.splitlines() if l.startswith("edl_lam0.1_seed0"))
    assert "0.610" in line and "0.900" in line
    assert "lambda_max" in out and "0.1" in out.split("lambda_max")[-1]
