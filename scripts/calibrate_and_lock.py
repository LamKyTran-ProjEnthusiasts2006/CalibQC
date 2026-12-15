"""Chọn mọi tham số trên Val sạch và khoá vào một file. Chạy sau `evaluate.py --split val`.

    python scripts/calibrate_and_lock.py --val-results RESULTS_VAL --data ROOT --out configs/locked_params.json

Ghi: T (Temperature Scaling, mỗi seed Baseline), tau (FPR 5% trên ảnh sạch, mỗi phương pháp và seed),
theta (ngưỡng REVIEW của sản phẩm cho r = 5, 10, 20%), quality_bounds (từ ảnh Train), K, lambda_max,
mức shift, số lượt MC, ba so sánh chính và quy tắc chọn phương pháp cho sản phẩm.
Dừng với mã lỗi 1 nếu thiếu lượt train nào, trừ khi có --allow-partial (để thử quy trình sớm;
file khi đó có "partial": true và evaluate.py từ chối chấm Test với nó).
"""
import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import make_dataset  # noqa: E402
from src.datasets import get_dataset  # noqa: E402
from src.decision import PRODUCT_CANDIDATES, PRODUCT_DEFAULT, choose_theta, threshold_at_fpr  # noqa: E402
from src.metrics import metrics_from_histogram  # noqa: E402
from src.quality import fit_bounds, quality_metrics  # noqa: E402

FPR = 0.05
BUDGETS = (0.05, 0.10, 0.20)
SEEDS = (0, 1, 2, 3, 4)
METHODS = ("softmax", "mc_dropout", "ensemble", "edl")
PRODUCT_SCORE = {"softmax": "margin", "mc_dropout": "qfr_entropy", "edl": "qfr_vacuity"}
PRIMARY_COMPARISONS = [
    {"name": "mc_vs_margin", "pass_from": "softmax",
     "a": {"method": "mc_dropout", "score": "qfr_entropy"}, "b": {"method": "softmax", "score": "margin"}},
    {"name": "vacuity_vs_margin", "pass_from": "edl",
     "a": {"method": "edl", "score": "qfr_vacuity"}, "b": {"method": "edl", "score": "margin"}},
    {"name": "vacuity_vs_entropy", "pass_from": "edl",
     "a": {"method": "edl", "score": "qfr_vacuity"}, "b": {"method": "edl", "score": "qfr_entropy"}},
]


def fit_temperature(hist) -> float:
    """T làm NLL nhỏ nhất trên histogram pixel của Softmax (Val sạch). Dò lưới log rồi thu hẹp."""
    hist = torch.as_tensor(np.asarray(hist))
    nll = lambda log_t: metrics_from_histogram(hist, temperature=math.exp(log_t))["nll"]  # noqa: E731
    grid = np.linspace(math.log(0.05), math.log(20), 121)
    best = int(np.argmin([nll(v) for v in grid]))
    lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    for _ in range(40):  # tìm kiếm tam phân; NLL theo log T có một cực tiểu trong khoảng này
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        lo, hi = (lo, m2) if nll(m1) < nll(m2) else (m1, hi)
    return float(math.exp((lo + hi) / 2))


def score_values(rows, score, tau):
    if score == "margin":
        return np.array([-abs(float(r["s"]) - tau) for r in rows])
    return np.array([float(r[f"u_{score}"]) for r in rows])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val-results", required=True)
    parser.add_argument("--data", help="mặc định: thư mục ảnh của bộ dữ liệu")
    parser.add_argument("--out", help="mặc định: locked_params.json trong thư mục cấu hình của bộ dữ liệu")
    parser.add_argument("--split-file", help="mặc định: split.json của bộ dữ liệu")
    parser.add_argument("--allow-partial", action="store_true")
    cfg = parser.parse_args(argv)

    results = Path(cfg.val_results)
    meta = json.loads((results / "meta.json").read_text(encoding="utf-8"))
    spec = get_dataset(meta["dataset"])  # bộ dữ liệu lấy từ lần chấm Val, không cho chọn lệch
    data, split_file = cfg.data or str(spec.data_root), cfg.split_file or str(spec.split_file)
    with open(results / "results.csv", encoding="utf-8") as f:
        clean = [r for r in csv.DictReader(f) if r["shift"] == "clean"]
    hist = np.load(results / "histograms.npz")
    groups = {}
    for r in clean:
        groups.setdefault((r["method"], r["seed"]), []).append(r)

    expected = {(m, str(s)) for m in ("softmax", "mc_dropout", "edl") for s in SEEDS} | {("ensemble", "-1")}
    missing = sorted(expected - set(groups))
    if missing and not cfg.allow_partial:
        print(f"Thiếu {len(missing)} nhóm phương pháp/seed trên Val, ví dụ {missing[:4]}. Không khoá.")
        return 1

    tau, theta, temperature = {}, {}, {}
    for (method, seed), rows in sorted(groups.items()):
        s_clean = [float(r["s"]) for r in rows if r["has_defect"] == "0"]
        tau.setdefault(method, {})[seed] = threshold_at_fpr(s_clean, FPR)
        if method in PRODUCT_SCORE:
            t = tau[method][seed]
            passed = np.array([float(r["s"]) < t for r in rows])
            u = score_values(rows, PRODUCT_SCORE[method], t)
            theta.setdefault(method, {})[seed] = {str(b): choose_theta(u[passed], len(rows), b) for b in BUDGETS}
        if method == "softmax":
            temperature[seed] = fit_temperature(hist[f"softmax|{seed}|clean|0|all"])

    train = make_dataset(data, "train", split_file=split_file, pad_size=spec.pad_size)
    quality_bounds = fit_bounds([quality_metrics(train.load(i)[0]) for i in range(len(train))])
    runs_cfg = json.loads((ROOT / "configs" / "runs.json").read_text(encoding="utf-8"))
    locked = {
        "partial": bool(missing), "missing": [list(m) for m in missing],
        "dataset": spec.name, "pad_size": list(spec.pad_size), "K": meta["K"], "lambda_max": meta["lambda_max"] or runs_cfg["lambda_max"],
        "shift_params": meta["shift_params"], "mc_passes": meta["mc_passes"], "fpr": FPR, "budgets": list(BUDGETS),
        "T": temperature, "tau": tau, "theta": theta, "quality_bounds": quality_bounds,
        "primary_comparisons": PRIMARY_COMPARISONS, "primary_budget": 0.10, "n_boot": 2000,
        "product_rule": {"candidates": PRODUCT_CANDIDATES, "default": PRODUCT_DEFAULT, "alpha": 0.05,
                         "rule": "chọn ứng viên có hiệu âm và p sau Holm < alpha, hiệu âm nhất; không có thì dùng default"},
        "val_results_commit": meta.get("git_commit"),
    }
    out = Path(cfg.out or spec.locked_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(locked, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    print(f"Đã ghi {out}{' (PARTIAL: chưa đủ lượt train)' if missing else ''}")
    print("T:", {k: round(v, 3) for k, v in temperature.items()})
    print("tau:", {m: {s: round(v, 4) for s, v in d.items()} for m, d in tau.items()})
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
