"""Train một mô hình với một seed.

    python scripts/train.py --method {base,edl} --seed N --epochs 50 --data ROOT --out RUN_DIR
                            [--lambda-max L] [--resume]
    python scripts/train.py --method {base,edl} --data ROOT --out RUN_DIR --overfit 8
    python scripts/train.py --method {base,edl} --data ROOT --out RUN_DIR --benchmark

Ghi vào RUN_DIR:
    log.csv          một dòng tiêu đề, rồi đúng một dòng mỗi epoch đã xong
    last.pt          mọi thứ cần để train tiếp; thu nhỏ lại khi đã train xong
    best_weights.pt  model.state_dict() có Pixel-AUPRC Val cao nhất
    done.json        ghi khi đã đủ epoch: cấu hình, git commit, phiên bản torch, GPU, epoch tốt nhất

--resume    có last.pt thì train tiếp, không có thì train từ đầu. last.pt là nguồn duy nhất:
            log.csv và best_weights.pt được ghi lại theo nó, vì runs.py có thể chép các file
            ở những thời điểm khác nhau.
--overfit   học thuộc N ảnh lỗi; trả mã lỗi 1 nếu Dice ở chế độ eval không vượt 0,95.
--benchmark in VRAM đỉnh, số ảnh/giây của DataLoader, khi train và khi suy luận.
Mọi file ghi ra file tạm rồi os.replace, để không ai đọc phải file đang ghi dở.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # để import được src/ khi gọi `python scripts/train.py`

from src.dataset import make_dataset  # noqa: E402
from src.datasets import DATASETS, get_dataset  # noqa: E402
from src.losses import baseline_loss, edl_loss  # noqa: E402
from src.metrics import average_precision, metrics_from_histogram, pixel_histogram  # noqa: E402
from src.model import CalibUNet  # noqa: E402
from src.uncertainty import (  # noqa: E402
    MC_PASSES,
    image_defect_score,
    mc_dropout_samples,
    predict_edl,
    predict_softmax,
)

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 5
KL_RAMP_EPOCHS = 10
OVERFIT_STEPS = 400
OVERFIT_DICE = 0.95
BENCHMARK_STEPS = 20
# Cấu hình phải giống hệt nhau thì mới được train tiếp từ last.pt.
CONFIG_KEYS = ("dataset", "method", "seed", "epochs", "batch_size", "lambda_max", "pretrained")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=["base", "edl"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--dataset", choices=list(DATASETS), default="ksdd2")
    parser.add_argument("--data", help="mặc định: thư mục ảnh của bộ dữ liệu")
    parser.add_argument("--out", required=True)
    parser.add_argument("--lambda-max", type=float, help="trọng số KL tối đa, bắt buộc khi train EDL")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false", help="chỉ dùng cho test")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overfit", type=int, metavar="N")
    parser.add_argument("--benchmark", action="store_true")
    cfg = parser.parse_args(argv)
    cfg.spec = get_dataset(cfg.dataset)
    cfg.data = cfg.data or str(cfg.spec.data_root)
    if cfg.method == "base":
        cfg.lambda_max = None
    elif cfg.lambda_max is None:
        if not (cfg.overfit or cfg.benchmark):
            parser.error("--method edl cần --lambda-max")
        cfg.lambda_max = 0.1  # hai chế độ kiểm tra chỉ cần một giá trị hợp lý
    return cfg


# ======================================================================
# Các phần của vòng lặp train
# ======================================================================

def lr_factor(step, steps_per_epoch, epochs):
    """Hệ số nhân learning rate: tăng thẳng trong 5 epoch đầu, rồi giảm theo cosine về 0."""
    warmup = WARMUP_EPOCHS * steps_per_epoch
    if step < warmup:
        return (step + 1) / warmup
    progress = (step + 1 - warmup) / max(epochs * steps_per_epoch - warmup, 1)
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def kl_weight(epoch, lambda_max):
    """lambda_t = lambda_max * min(1, epoch / 10). Epoch đếm từ 1.

    Phạt KL mạnh ngay từ đầu sẽ xoá bằng chứng trước khi mô hình kịp học vùng lỗi.
    """
    return lambda_max * min(1.0, epoch / KL_RAMP_EPOCHS)


def compute_loss(cfg, logits, y, valid, epoch):
    """Điểm khác nhau duy nhất giữa Baseline và EDL."""
    if cfg.method == "base":
        return baseline_loss(logits, y, valid)
    return edl_loss(logits, y, valid, kl_weight(epoch, cfg.lambda_max))


def predict_prob_fg(cfg, logits):
    """Xác suất lỗi [B, H, W] theo đúng phương pháp."""
    return (predict_softmax if cfg.method == "base" else predict_edl)(logits)["prob_fg"]


def autocast(device):
    """fp16 trên GPU. Trên CPU thì giữ float32."""
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


def dataset_for(cfg, split, augment=False):
    return make_dataset(cfg.data, split, augment=augment, split_file=cfg.spec.split_file, pad_size=cfg.spec.pad_size)


def make_loader(ds, cfg, shuffle, device):
    return DataLoader(ds, cfg.batch_size, shuffle=shuffle, num_workers=cfg.workers,
                      pin_memory=device.type == "cuda")


def build_training(cfg, device, steps_per_epoch):
    """Cùng seed thì Baseline và EDL bắt đầu từ cùng một bộ trọng số."""
    torch.manual_seed(cfg.seed)
    model = CalibUNet(pretrained=cfg.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, steps_per_epoch, cfg.epochs))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    return model, optimizer, scheduler, scaler


def train_step(model, batch, optimizer, scaler, cfg, device, epoch):
    """Một bước cập nhật trọng số. Trả về loss, vẫn nằm trên GPU để không phải chờ."""
    x, y, valid = (t.to(device, non_blocking=True) for t in batch[:3])
    optimizer.zero_grad(set_to_none=True)
    with autocast(device):
        logits = model(x)
    loss = compute_loss(cfg, logits, y, valid, epoch)  # ngoài autocast: float32
    scaler.scale(loss).backward()
    scaler.step(optimizer)                              # tự bỏ qua bước có gradient vô hạn
    scaler.update()
    return loss.detach()


def train_one_epoch(model, loader, optimizer, scheduler, scaler, cfg, device, *, epoch):
    model.train()
    total = torch.zeros((), device=device)
    for batch in loader:
        total += train_step(model, batch, optimizer, scaler, cfg, device, epoch) * len(batch[0])
        scheduler.step()
    loss = total.item() / len(loader.dataset)
    if not math.isfinite(loss):
        raise RuntimeError(f"Loss không hữu hạn ở epoch {epoch}")
    return loss


@torch.no_grad()
def validate(model, loader, cfg, device):
    """Pixel-AUPRC (dùng chọn checkpoint), ECE, NLL và Image-AP trên Val sạch."""
    model.eval()
    hist, scores, labels = 0, [], []
    for x, y, valid, _ in loader:
        x, y, valid = x.to(device), y.to(device), valid.to(device)
        with autocast(device):
            logits = model(x)
        prob_fg = predict_prob_fg(cfg, logits)
        hist = hist + pixel_histogram(prob_fg, y, valid)
        scores += image_defect_score(prob_fg, valid).tolist()
        labels += y.flatten(1).any(dim=1).tolist()
    pixel = metrics_from_histogram(hist)
    return {"val_auprc": pixel["auprc"], "val_image_ap": average_precision(labels, scores),
            "val_ece": pixel["ece"], "val_nll": pixel["nll"]}


# ======================================================================
# Ghi file
# ======================================================================

def atomic_write(path, write):
    """Gọi write(đường dẫn tạm) rồi đổi tên."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def save_torch(path, obj):
    atomic_write(path, lambda tmp: torch.save(obj, tmp))


def save_json(path, obj):
    text = json.dumps(obj, indent=1, ensure_ascii=False) + "\n"
    atomic_write(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def save_log(path, history):
    def write(tmp):
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    atomic_write(path, write)


def environment(device):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return {"git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}


# ======================================================================
# Ba chế độ chạy
# ======================================================================

def run_training(cfg, device) -> int:
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists() and cfg.resume:
        print(f"{out} đã train xong")
        return 0
    if (out / "last.pt").exists() and not cfg.resume:
        raise SystemExit(f"{out} đã có last.pt. Thêm --resume để train tiếp, hoặc xoá thư mục để train lại.")

    train_loader = make_loader(dataset_for(cfg, "train", augment=True), cfg, True, device)
    val_loader = make_loader(dataset_for(cfg, "val"), cfg, False, device)
    model, optimizer, scheduler, scaler = build_training(cfg, device, len(train_loader))
    parts = {"model": model, "optimizer": optimizer, "scheduler": scheduler, "scaler": scaler}
    config = {k: getattr(cfg, k) for k in CONFIG_KEYS}
    history, best_weights = [], None

    if (out / "last.pt").exists():
        state = torch.load(out / "last.pt", map_location=device, weights_only=True)
        changed = [k for k in CONFIG_KEYS if state["config"][k] != config[k]]
        if changed:
            raise SystemExit(f"{out}/last.pt được train với {changed} khác lệnh hiện tại: {state['config']}")
        for name, part in parts.items():
            part.load_state_dict(state[name])
        history, best_weights = state["history"], state["best_weights"]
        save_log(out / "log.csv", history)
        save_torch(out / "best_weights.pt", best_weights)
        print(f"Train tiếp sau epoch {len(history)}")

    for epoch in range(len(history) + 1, cfg.epochs + 1):
        start = time.time()
        # Seed theo epoch: thứ tự ảnh, augmentation và dropout không phụ thuộc việc có bị ngắt hay không,
        # và Baseline với EDL cùng seed nhận đúng cùng một dãy batch.
        torch.manual_seed(cfg.seed * 10_000 + epoch)
        lr = optimizer.param_groups[0]["lr"]
        loss = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, cfg, device, epoch=epoch)
        val = validate(model, val_loader, cfg, device)
        is_best = not history or val["val_auprc"] > max(r["val_auprc"] for r in history)
        history.append({"epoch": epoch, "val_auprc": val["val_auprc"], "val_image_ap": val["val_image_ap"],
                        "val_ece": val["val_ece"], "val_nll": val["val_nll"],
                        "train_loss": loss, "lr": lr, "seconds": round(time.time() - start, 1)})
        if is_best:
            best_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        save_torch(out / "last.pt", {**{name: part.state_dict() for name, part in parts.items()},
                                     "config": config, "history": history, "best_weights": best_weights})
        if is_best:
            save_torch(out / "best_weights.pt", best_weights)
        save_log(out / "log.csv", history)
        print(f"epoch {epoch:>3}/{cfg.epochs}  loss {loss:.4f}  AUPRC {val['val_auprc']:.4f}  "
              f"Image-AP {val['val_image_ap']:.4f}  {history[-1]['seconds']:.0f} s{'  *' if is_best else ''}",
              flush=True)

    best = max(history, key=lambda r: r["val_auprc"])
    save_json(out / "done.json", {"config": config, "best_epoch": best["epoch"], "best_val_auprc": best["val_auprc"],
                                  "best_val_image_ap": best["val_image_ap"],
                                  "train_seconds": sum(r["seconds"] for r in history), **environment(device)})
    # Đã xong thì optimizer và bản sao trọng số không còn dùng; giữ lại sẽ tốn khoảng 400 MB mỗi lượt.
    save_torch(out / "last.pt", {"config": config, "history": history})
    return 0


def run_overfit(cfg, device) -> int:
    """Học thuộc N ảnh lỗi. Không đạt nghĩa là mô hình, loss hoặc nhãn có lỗi."""
    ds = dataset_for(cfg, "train")
    items = []
    for i in range(len(ds)):
        item = ds[i]
        if item[1].any():
            items.append(item)
        if len(items) == cfg.overfit:
            break
    batch = [torch.stack(tensors).to(device) for tensors in list(zip(*items))[:3]]
    x, y, valid = batch
    print("Ảnh dùng để học thuộc:", [item[3] for item in items])

    model, optimizer, _, scaler = build_training(cfg, device, steps_per_epoch=1)
    for group in optimizer.param_groups:
        group["lr"] = LEARNING_RATE  # learning rate cố định, không warmup
    dice = 0.0
    for step in range(1, OVERFIT_STEPS + 1):
        model.train()
        loss = train_step(model, batch, optimizer, scaler, cfg, device, epoch=KL_RAMP_EPOCHS)
        if step % 20 == 0 or step == OVERFIT_STEPS:
            model.eval()
            with torch.no_grad(), autocast(device):
                logits = model(x)
            pred = (predict_prob_fg(cfg, logits) >= 0.5) & valid.bool()
            dice = (2 * (pred & (y == 1)).sum() / (pred.sum() + y.sum())).item()
            print(f"bước {step:>3}  loss {loss.item():.4f}  Dice {dice:.4f}", flush=True)
            if dice > OVERFIT_DICE:
                print(f"ĐẠT: Dice vượt {OVERFIT_DICE}")
                return 0
    print(f"KHÔNG ĐẠT: Dice {dice:.4f} sau {OVERFIT_STEPS} bước")
    return 1


def run_benchmark(cfg, device) -> int:
    """Đo từng phần riêng, để biết nút nghẽn là CPU đọc ảnh hay GPU."""
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    def speed(fn, n_steps):
        """Ảnh/giây của fn, sau một lần chạy nháp không tính giờ."""
        fn()
        sync()
        start = time.perf_counter()
        for _ in range(n_steps):
            fn()
        sync()
        return n_steps * cfg.batch_size / (time.perf_counter() - start)

    ds = dataset_for(cfg, "train", augment=True)
    start, n_loaded = time.perf_counter(), 0
    for i, batch in enumerate(make_loader(ds, cfg, True, device), 1):
        n_loaded += len(batch[0])
        if i == BENCHMARK_STEPS:
            break
    report = {"batch_size": cfg.batch_size, "workers": cfg.workers,
              "loader_img_s": n_loaded / (time.perf_counter() - start)}

    batch = [torch.stack([t] * cfg.batch_size).to(device) for t in ds[0][:3]]
    model, optimizer, _, scaler = build_training(cfg, device, steps_per_epoch=1)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    report["train_img_s"] = speed(lambda: train_step(model, batch, optimizer, scaler, cfg, device, 1), BENCHMARK_STEPS)
    if device.type == "cuda":
        report["train_vram_gb"] = torch.cuda.max_memory_reserved() / 2**30
        report["total_vram_gb"] = torch.cuda.get_device_properties(device).total_memory / 2**30

    @torch.no_grad()
    def infer():
        with autocast(device):
            predict_softmax(model(batch[0]))

    def infer_mc():
        with autocast(device):
            mc_dropout_samples(model, batch[0])

    model.eval()
    report["softmax_img_s"] = speed(infer, BENCHMARK_STEPS)
    report["mc_dropout_img_s"] = speed(infer_mc, max(BENCHMARK_STEPS // 5, 1))
    epoch_minutes = len(ds) / min(report["loader_img_s"], report["train_img_s"]) / 60
    report["est_train_minutes"] = epoch_minutes * cfg.epochs
    report.update(environment(device))

    print(f"DataLoader ({cfg.workers} worker)  {report['loader_img_s']:8.1f} ảnh/giây")
    print(f"Train, batch {cfg.batch_size:<3}         {report['train_img_s']:8.1f} ảnh/giây")
    print(f"Suy luận một lượt         {report['softmax_img_s']:8.1f} ảnh/giây")
    print(f"MC-Dropout {MC_PASSES} lượt        {report['mc_dropout_img_s']:8.1f} ảnh/giây")
    if "train_vram_gb" in report:
        print(f"VRAM đỉnh khi train       {report['train_vram_gb']:8.1f} / {report['total_vram_gb']:.1f} GB")
    print(f"Ước tính {cfg.epochs} epoch, chưa kể Val: {report['est_train_minutes']:.0f} phút")
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    save_json(Path(cfg.out) / "benchmark.json", report)
    return 0


def main(argv=None) -> int:
    cfg = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True  # mọi batch cùng kích thước nên đáng để dò thuật toán nhanh nhất
    if cfg.overfit:
        return run_overfit(cfg, device)
    if cfg.benchmark:
        return run_benchmark(cfg, device)
    return run_training(cfg, device)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
