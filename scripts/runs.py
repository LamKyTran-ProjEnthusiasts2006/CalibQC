"""Chia các lượt train cho hai người và giữ bản sao ở thư mục chung.

    python scripts/runs.py status --runs-dir runs --shared-dir <thư mục chung>/runs
    python scripts/runs.py train  --member A --data data/KolektorSDD2 --runs-dir runs --shared-dir ...

Danh sách lượt train nằm ở configs/runs.json. Mỗi lượt là một thư mục do train.py ghi:
    log.csv          một dòng mỗi epoch
    last.pt          trạng thái để train tiếp
    best_weights.pt  trọng số tốt nhất theo Pixel-AUPRC trên Val
    done.json        chỉ ghi khi đã train đủ epoch
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "runs.json"
sys.path.insert(0, str(CONFIG.parent.parent))
from src.datasets import get_dataset  # noqa: E402
TRAIN_SCRIPT = Path(__file__).resolve().parent / "train.py"
SYNC_SECONDS = 600  # 10 phút một lần: Drive chậm và có giới hạn lượt ghi


class TrainError(RuntimeError):
    pass


@dataclass(frozen=True)
class Run:
    name: str
    method: str          # "base" hoặc "edl"
    seed: int
    lam: float | None    # lambda_max, chỉ dùng cho EDL
    owner: str

    @property
    def ready(self) -> bool:
        return self.method == "base" or self.lam is not None


def list_runs(cfg, dataset="ksdd2") -> list[Run]:
    """Mọi lượt train. Với KolektorSDD2, EDL seed 0 chạy với từng lambda thử nghiệm; các seed khác chờ lambda_max.

    Bộ thứ hai (Magnetic Tile) dùng lại lambda_max đã chọn trên KolektorSDD2, không chạy lượt thử.
    """
    runs = []
    for owner, seeds in cfg["owners"].items():
        for seed in seeds:
            runs.append(Run(f"base_seed{seed}", "base", seed, None, owner))
            pilot = seed == 0 and dataset == "ksdd2"
            lams = list(cfg["pilot_lambdas"]) if pilot else [cfg["lambda_max"]]
            if pilot and cfg["lambda_max"] is not None and cfg["lambda_max"] not in lams:
                lams.append(cfg["lambda_max"])
            for lam in lams:
                name = f"edl_seed{seed}" if lam is None else f"edl_lam{float(lam)}_seed{seed}"
                runs.append(Run(name, "edl", seed, lam, owner))
    return runs


def epochs_done(folder) -> int:
    log = Path(folder) / "log.csv"
    return max(len(log.read_text(encoding="utf-8").splitlines()) - 1, 0) if log.exists() else 0


def is_done(folder) -> bool:
    return (Path(folder) / "done.json").exists()


def sync_dir(src, dst) -> list[str]:
    """Chép file mới hoặc đã đổi từ src sang dst. Trả về tên các file đã chép.

    Chép ra file tạm rồi đổi tên, để người kia không đọc phải file đang chép dở.
    `done.json` chép sau cùng: thấy nó nghĩa là các file còn lại đã đủ.
    """
    src, dst = Path(src), Path(dst)
    if not src.is_dir():
        return []
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    files = [p for p in src.iterdir() if p.is_file() and p.suffix != ".tmp"]
    for path in sorted(files, key=lambda p: (p.name == "done.json", p.name)):
        target, stat = dst / path.name, path.stat()
        if target.exists() and target.stat().st_size == stat.st_size and target.stat().st_mtime >= stat.st_mtime:
            continue
        tmp = dst / (path.name + ".tmp")
        shutil.copyfile(path, tmp)
        os.replace(tmp, target)
        copied.append(path.name)
    return copied


def _stream(cmd) -> int:
    """Chạy lệnh và in từng dòng ra notebook ngay khi có."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace", env=env) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
        except BaseException:  # bấm dừng trong notebook thì dừng luôn train.py
            process.terminate()
            raise
    return process.returncode


def train_one(run, cfg, runs_dir, shared_dir, data, train_cmd, dataset="ksdd2"):
    local, shared = Path(runs_dir) / run.name, Path(shared_dir) / run.name
    if epochs_done(shared) > epochs_done(local):
        print(f"[{run.name}] lấy lại bản ở thư mục chung, đã xong {epochs_done(shared)} epoch")
        sync_dir(shared, local)
    cmd = [*train_cmd, "--method", run.method, "--seed", str(run.seed), "--epochs", str(cfg["epochs"]),
           "--dataset", dataset, "--data", str(data), "--out", str(local), "--resume"]
    if run.method == "edl":
        cmd += ["--lambda-max", str(float(run.lam))]
    print(f"[{run.name}] bắt đầu", flush=True)

    stop = threading.Event()

    def keep_syncing():
        while not stop.wait(SYNC_SECONDS):
            try:
                sync_dir(local, shared)
            except OSError as error:  # Drive đôi khi lỗi tạm thời; lần sau chép lại
                print(f"[{run.name}] chưa chép được sang thư mục chung: {error}", flush=True)

    worker = threading.Thread(target=keep_syncing, daemon=True)
    worker.start()
    try:
        code = _stream(cmd)
    finally:  # kể cả khi lỗi hoặc bị bấm dừng, vẫn giữ lại phần đã train
        stop.set()
        worker.join()
        sync_dir(local, shared)
    if code != 0:
        raise TrainError(f"{run.name}: train.py dừng với mã lỗi {code}")
    if not is_done(local):
        raise TrainError(f"{run.name}: train.py kết thúc nhưng không ghi done.json")


def train_member(member, cfg, runs_dir, shared_dir, data, train_cmd=None, dataset="ksdd2") -> list[str]:
    """Train lần lượt các lượt của một người, bỏ qua lượt đã xong hoặc chưa sẵn sàng."""
    train_cmd = train_cmd or [sys.executable, str(TRAIN_SCRIPT)]
    mine = [r for r in list_runs(cfg, dataset) if r.owner == member]
    if not mine:
        raise SystemExit(f"Không có lượt nào cho '{member}'. Các tên hợp lệ: {list(cfg['owners'])}")
    trained = []
    for run in mine:
        if not run.ready:
            print(f"[{run.name}] bỏ qua: chưa điền lambda_max trong configs/runs.json")
        elif is_done(Path(shared_dir) / run.name):
            print(f"[{run.name}] đã xong")
        else:
            train_one(run, cfg, runs_dir, shared_dir, data, train_cmd, dataset)
            trained.append(run.name)
    return trained


def best_scores(folders):
    """(AUPRC, Image-AP) Val tốt nhất từ done.json, hoặc None nếu lượt chưa xong."""
    for folder in folders:
        done = Path(folder) / "done.json"
        if done.exists():
            info = json.loads(done.read_text(encoding="utf-8"))
            return info.get("best_val_auprc"), info.get("best_val_image_ap")
    return None


def print_status(cfg, runs_dir, shared_dir, dataset="ksdd2"):
    print(f"{'lượt':<22}{'người':<7}{'trạng thái':<12}{'epoch':<8}{'AUPRC Val':<11}Image-AP Val")
    pilots = {}
    for run in list_runs(cfg, dataset):
        folders = [Path(runs_dir) / run.name, Path(shared_dir) / run.name]
        epochs = max(epochs_done(f) for f in folders)
        scores = best_scores(folders)
        if scores:
            state = "xong"
        elif epochs:
            state = "đang dở"
        else:
            state = "chưa chạy" if run.ready else "chờ lambda"
        cols = f"{scores[0]:<11.3f}{scores[1]:.3f}" if scores and None not in scores else ""
        progress = f"{epochs}/{cfg['epochs']}"
        print(f"{run.name:<22}{run.owner:<7}{state:<12}{progress:<8}{cols}")
        if run.method == "edl" and run.seed == 0 and scores and scores[0] is not None:
            pilots[run.lam] = scores[0]
    if cfg["lambda_max"] is None and len(pilots) >= 2:
        best = max(pilots, key=pilots.get)
        print(f"\nGợi ý lambda_max = {best} (AUPRC Val cao nhất trong các lượt thử EDL seed 0). "
              f"Điền vào configs/runs.json, commit, push, rồi chạy lại ô 3.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["status", "train"])
    parser.add_argument("--runs-dir", default="runs", help="ổ của máy đang chạy")
    parser.add_argument("--shared-dir", required=True, help="thư mục cả nhóm cùng thấy")
    parser.add_argument("--member")
    parser.add_argument("--dataset", default="ksdd2", choices=["ksdd2", "mt"])
    parser.add_argument("--data", help="mặc định: thư mục ảnh của bộ dữ liệu")
    args = parser.parse_args(argv)
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if args.command == "train":
        try:
            data = args.data or str(get_dataset(args.dataset).data_root)
            train_member(args.member, cfg, args.runs_dir, args.shared_dir, data, dataset=args.dataset)
        except TrainError as error:
            print(f"LỖI: {error}")
            return 1
    print_status(cfg, args.runs_dir, args.shared_dir, args.dataset)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
