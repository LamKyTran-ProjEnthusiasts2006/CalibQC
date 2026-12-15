"""Chấm mọi phương pháp, mọi seed, ở từng điều kiện ảnh. Xuất CSV từng ảnh và histogram pixel.

    python scripts/evaluate.py --split val  --runs-dir RUNS --data ROOT --out RESULTS_VAL
    python scripts/evaluate.py --split test --runs-dir RUNS --data ROOT --out RESULTS_TEST --locked configs/locked_params.json

Không tính quyết định PASS/FAIL ở đây: CSV giữ điểm thô (s, u), còn tau và theta áp ở bước sau.
Nhờ vậy cùng một lần chấm Val dùng được cho cả việc chọn tau (calibrate_and_lock.py) lẫn chỉnh shift.

Ghi vào OUT:
    parts/<shift>_<mức>.csv, .npz   một điều kiện; có rồi thì lần sau bỏ qua (chạy tiếp được khi bị ngắt)
    results.csv                     một dòng = ảnh x phương pháp x seed x điều kiện; Ensemble có seed = -1
    histograms.npz                  "phương pháp|seed|shift|mức|all/band" -> int64 [2, 10000]
    edl_pixels.npz                  mẫu pixel cố định của EDL: vacuity, entropy, sai hay đúng
    meta.json                       seed, lượt train, tham số, commit
--split test chỉ chạy ở commit có tag `locked` (Magnetic Tile: `locked-mt`), không có thay đổi chưa commit.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.checkpoints import load_model, run_name  # noqa: E402
from src.dataset import encode, make_dataset  # noqa: E402
from src.datasets import DATASETS, get_dataset  # noqa: E402
from src.metrics import get_defect_band_mask, pixel_histogram  # noqa: E402
from src.quality import QUALITY_NAMES, quality_metrics  # noqa: E402
from src.shifts import CONDITIONS, SHIFT_PARAMS, make_shift  # noqa: E402
from src.uncertainty import (  # noqa: E402
    MC_PASSES,
    aggregate_plm,
    aggregate_qfr_floor,
    image_defect_score,
    mc_dropout_samples,
    predict_edl,
    predict_from_samples,
    predict_softmax,
)

PIXELS_PER_IMAGE = 256
SCORE_COLUMNS = ["s", "s_ts", "n_fg", "u_qfr_entropy", "u_plm_entropy", "u_qfr_mi", "u_qfr_vacuity"]
COLUMNS = ["image_id", "has_defect", "defect_area", "shift", "severity", "method", "seed",
           *SCORE_COLUMNS, *QUALITY_NAMES]


def git(*args) -> str:
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ""


def locked_tag(dataset) -> str:
    """Mỗi bộ dữ liệu khoá riêng: `locked` cho KolektorSDD2, `locked-mt` cho Magnetic Tile."""
    return "locked" if dataset == "ksdd2" else f"locked-{dataset}"


def parse_conditions(items):
    if items == ["all"]:
        return list(CONDITIONS)
    out = []
    for item in items:
        shift, _, severity = item.partition(":")
        condition = (shift, int(severity or 0))
        if condition not in CONDITIONS:
            raise SystemExit(f"Điều kiện không hợp lệ: {item}. Ví dụ: clean, gaussian_noise:3, all")
        out.append(condition)
    return out


class QualityDataset(Dataset):
    """Như dataset gốc, kèm 4 chỉ số chất lượng của ảnh sau shift (tính trên ảnh chưa đệm)."""

    def __init__(self, base, pad_size):
        self.base, self.pad_size = base, pad_size

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        img, mask, img_id = self.base.load(index)
        q = quality_metrics(img)
        return (*encode(img, mask, pad_size=self.pad_size), img_id, torch.tensor([q[n] for n in QUALITY_NAMES], dtype=torch.float64))


def image_scores(pred, valid, k_floor) -> dict:
    """Điểm cấp ảnh từ một dự đoán: dict tên cột -> tensor [B]."""
    prob = pred["prob_fg"]
    out = {
        "s": image_defect_score(prob, valid),
        "n_fg": ((prob >= 0.5) & valid.bool()).flatten(1).sum(1).float(),
        "u_qfr_entropy": aggregate_qfr_floor(pred["entropy"], prob, valid, k_floor),
        "u_plm_entropy": aggregate_plm(pred["entropy"], valid),
    }
    if "mutual_info" in pred:
        out["u_qfr_mi"] = aggregate_qfr_floor(pred["mutual_info"], prob, valid, k_floor)
    if "vacuity" in pred:
        out["u_qfr_vacuity"] = aggregate_qfr_floor(pred["vacuity"], prob, valid, k_floor)
    return out


def pixel_sample(img_id, valid):
    """Chỉ số PIXELS_PER_IMAGE pixel thật, cố định theo ảnh: mọi seed và điều kiện dùng cùng pixel."""
    real = np.flatnonzero(valid.flatten().cpu().numpy())
    rng = np.random.default_rng(zlib.crc32(img_id.encode("utf-8")))
    return torch.from_numpy(rng.choice(real, min(PIXELS_PER_IMAGE, len(real)), replace=False))


def evaluate_condition(models, ds, cfg, device, shift, severity):
    """Chấm một điều kiện. Trả về (danh sách dòng CSV, dict mảng cho npz)."""
    loader = DataLoader(QualityDataset(ds, cfg.spec.pad_size), cfg.batch_size, num_workers=cfg.workers)
    rows, arrays = [], {}
    amp = torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")

    def add_hist(method, seed, prob, y, valid):
        for part, mask in (("all", valid), ("band", get_defect_band_mask(y, valid))):
            key = f"hist|{method}|{seed}|{shift}|{severity}|{part}"
            arrays[key] = arrays.get(key, 0) + pixel_histogram(prob, y, mask).cpu().numpy()

    for x, y, valid, ids, quality in loader:
        x, y, valid = x.to(device), y.to(device), valid.to(device)
        common = [{"image_id": i, "has_defect": int(y[b].any()), "defect_area": int((y[b] * valid[b]).sum()),
                   "shift": shift, "severity": severity, **dict(zip(QUALITY_NAMES, quality[b].tolist()))}
                  for b, i in enumerate(ids)]

        def add_rows(method, seed, scores):
            for b, base in enumerate(common):
                rows.append({**base, "method": method, "seed": seed,
                             **{c: float(scores[c][b]) if c in scores else float("nan") for c in SCORE_COLUMNS}})

        member_probs = []
        for seed, model in models["base"].items():
            model.eval()
            with torch.no_grad(), amp:
                logits = model(x)
            pred = predict_softmax(logits)
            scores = image_scores(pred, valid, cfg.k_floor)
            if str(seed) in cfg.temperature:
                pred_ts = predict_softmax(logits, cfg.temperature[str(seed)])
                scores["s_ts"] = image_defect_score(pred_ts["prob_fg"], valid)
            add_rows("softmax", seed, scores)
            add_hist("softmax", seed, pred["prob_fg"], y, valid)
            member_probs.append(pred["prob_fg"])

            with amp:
                samples = mc_dropout_samples(model, x, cfg.mc_passes).float()
            model.eval()
            pred = predict_from_samples(samples)
            add_rows("mc_dropout", seed, image_scores(pred, valid, cfg.k_floor))
            add_hist("mc_dropout", seed, pred["prob_fg"], y, valid)

        if len(member_probs) >= 2:
            pred = predict_from_samples(torch.stack(member_probs))
            add_rows("ensemble", -1, image_scores(pred, valid, cfg.k_floor))
            add_hist("ensemble", -1, pred["prob_fg"], y, valid)

        for seed, model in models["edl"].items():
            with torch.no_grad(), amp:
                logits = model(x)
            pred = predict_edl(logits)
            add_rows("edl", seed, image_scores(pred, valid, cfg.k_floor))
            add_hist("edl", seed, pred["prob_fg"], y, valid)
            wrong = (pred["prob_fg"] >= 0.5).long() != y
            for b, img_id in enumerate(ids):
                idx = pixel_sample(img_id, valid[b])
                for name, value in (("vacuity", pred["vacuity"]), ("entropy", pred["entropy"]),
                                    ("wrong", wrong), ("label", y)):
                    key = f"pix|edl|{seed}|{shift}|{severity}|{name}"
                    arrays.setdefault(key, []).append(value[b].flatten()[idx.to(device)].float().cpu().numpy())
    arrays = {k: np.concatenate(v) if isinstance(v, list) else v for k, v in arrays.items()}
    return rows, arrays


def write_csv(path, rows):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def merge(out, conditions):
    """Gộp các phần thành results.csv, histograms.npz, edl_pixels.npz."""
    rows, hist, pix = [], {}, {}
    for shift, severity in conditions:
        part = out / "parts" / f"{shift}_{severity}"
        with open(part.with_suffix(".csv"), encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
        with np.load(part.with_suffix(".npz")) as data:
            for key in data.files:
                kind, name = key.split("|", 1)
                (hist if kind == "hist" else pix)[name] = data[key]
    write_csv(out / "results.csv", rows)
    np.savez_compressed(out / "histograms.npz", **hist)
    np.savez_compressed(out / "edl_pixels.npz", **pix)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--dataset", choices=list(DATASETS), default="ksdd2")
    parser.add_argument("--data", help="mặc định: thư mục ảnh của bộ dữ liệu")
    parser.add_argument("--out", required=True)
    parser.add_argument("--locked", help="configs/locked_params.json; bắt buộc với --split test")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--lambda-max", type=float, help="mặc định lấy từ locked hoặc configs/runs.json")
    parser.add_argument("--conditions", nargs="+", default=["all"], help="clean, gaussian_noise:3, ... hoặc all")
    parser.add_argument("--mc-passes", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--split-file", help="mặc định: split.json của bộ dữ liệu")
    cfg = parser.parse_args(argv)
    cfg.spec = get_dataset(cfg.dataset)
    cfg.data = cfg.data or str(cfg.spec.data_root)
    cfg.split_file = cfg.split_file or str(cfg.spec.split_file)
    return cfg


def main(argv=None) -> int:
    cfg = parse_args(argv)
    locked = json.loads(Path(cfg.locked).read_text(encoding="utf-8")) if cfg.locked else {}
    if cfg.split == "test":
        if not locked:
            raise SystemExit("--split test cần --locked: chỉ chấm Test sau khi khoá cấu hình (Mốc 3).")
        if locked.get("partial", True):
            raise SystemExit("locked_params.json chưa đủ mọi lượt train (partial). Không chấm Test.")
        tag = locked_tag(cfg.dataset)
        if tag not in git("tag", "--points-at", "HEAD").split() or git("status", "--porcelain"):
            raise SystemExit(f"Chấm Test phải ở đúng commit có tag `{tag}` và không có thay đổi chưa commit.")

    runs_cfg = json.loads((ROOT / "configs" / "runs.json").read_text(encoding="utf-8"))
    lambda_max = cfg.lambda_max if cfg.lambda_max is not None else locked.get("lambda_max", runs_cfg["lambda_max"])
    report = json.loads(cfg.spec.report_file.read_text(encoding="utf-8"))
    cfg.k_floor = locked.get("K", report["K"])
    cfg.mc_passes = cfg.mc_passes or locked.get("mc_passes", MC_PASSES)
    cfg.temperature = locked.get("T", {})
    shift_params = locked.get("shift_params", SHIFT_PARAMS)
    conditions = parse_conditions(cfg.conditions)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = Path(cfg.runs_dir)
    models = {"base": {s: load_model(runs / run_name("base", s, None), device) for s in cfg.seeds}, "edl": {}}
    if lambda_max is None:
        print("Chưa có lambda_max: bỏ qua EDL. Điền configs/runs.json hoặc truyền --lambda-max.")
    else:
        models["edl"] = {s: load_model(runs / run_name("edl", s, lambda_max), device) for s in cfg.seeds}

    out = Path(cfg.out)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    for shift, severity in conditions:
        part = out / "parts" / f"{shift}_{severity}"
        if part.with_suffix(".csv").exists():
            print(f"{shift} {severity}: đã có, bỏ qua")
            continue
        ds = make_dataset(cfg.data, cfg.split, shift=make_shift(shift, severity, shift_params),
                          split_file=cfg.split_file, pad_size=cfg.spec.pad_size)
        rows, arrays = evaluate_condition(models, ds, cfg, device, shift, severity)
        tmp = part.with_name(part.name + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, part.with_suffix(".npz"))
        write_csv(part.with_suffix(".csv"), rows)  # ghi sau cùng: có csv nghĩa là phần này đã đủ
        print(f"{shift} {severity}: {len(rows)} dòng", flush=True)

    merge(out, conditions)
    meta = {"dataset": cfg.dataset, "pad_size": list(cfg.spec.pad_size), "split": cfg.split, "seeds": cfg.seeds, "lambda_max": lambda_max, "conditions": conditions,
            "K": cfg.k_floor, "mc_passes": cfg.mc_passes, "shift_params": shift_params,
            "runs": {k: [run_name(k, s, lambda_max) for s in v] for k, v in models.items()},
            "git_commit": git("rev-parse", "HEAD") or None, "torch": torch.__version__,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Xong: {out / 'results.csv'}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
