"""Suy luận một ảnh cho sản phẩm, dùng đúng các hàm mà evaluate.py dùng để chấm.

    Predictor.from_locked(runs_dir, locked, method="mc_dropout", seed=0).predict(img)

Mỗi phương pháp đi với một điểm bất định cấp ảnh (khoá ở Mốc 3):
    softmax     Margin = -|s - tau|           bản đồ hiển thị: entropy
    mc_dropout  QFR có sàn K trên entropy     bản đồ hiển thị: entropy của xác suất trung bình
    edl         QFR có sàn K trên vacuity     bản đồ hiển thị: vacuity
"""
import time
from pathlib import Path

import torch

from src.checkpoints import load_model, run_name
from src.dataset import encode
from src.datasets import get_dataset
from src.uncertainty import (
    MC_PASSES,
    aggregate_qfr_floor,
    image_defect_score,
    mc_dropout_samples,
    predict_edl,
    predict_from_samples,
    predict_softmax,
)

PRODUCT_SCORE = {"softmax": "margin", "mc_dropout": "qfr_entropy", "edl": "qfr_vacuity"}


class Predictor:
    def __init__(self, model, method, tau, theta, k_floor, mc_passes=MC_PASSES, device="cpu", pad_size=None):
        """theta: {"0.05": ..., "0.1": ..., "0.2": ...}, ngưỡng REVIEW theo ngân sách người kiểm."""
        if method not in PRODUCT_SCORE:
            raise ValueError(f"Sản phẩm chỉ dùng {list(PRODUCT_SCORE)}, không phải {method!r}")
        self.model, self.method, self.score = model.eval(), method, PRODUCT_SCORE[method]
        self.tau, self.theta, self.k_floor, self.mc_passes = tau, theta, k_floor, mc_passes
        self.device = torch.device(device)
        # Khung của bộ dữ liệu mô hình đã train; mặc định như evaluate.py khi không nói gì: KolektorSDD2.
        self.pad_size = tuple(pad_size or get_dataset("ksdd2").pad_size)

    @classmethod
    def from_locked(cls, runs_dir, locked, method, seed=0, device="cpu"):
        kind = "edl" if method == "edl" else "base"
        model = load_model(Path(runs_dir) / run_name(kind, seed, locked["lambda_max"]), device)
        return cls(model, method, locked["tau"][method][str(seed)], locked["theta"][method][str(seed)],
                   locked["K"], locked.get("mc_passes", MC_PASSES), device, locked.get("pad_size"))

    @torch.no_grad()
    def predict(self, img) -> dict:
        """img uint8 [h, w, 3]. Trả về prob, unc (numpy [h, w]), s, u, n_fg, seconds."""
        start = time.perf_counter()
        x, _, valid = encode(img, pad_size=self.pad_size)
        x, valid = x[None].to(self.device), valid[None].to(self.device)
        if self.method == "mc_dropout":
            pred = predict_from_samples(mc_dropout_samples(self.model, x, self.mc_passes))
            self.model.eval()
            unc = pred["entropy"]
        elif self.method == "edl":
            pred = predict_edl(self.model(x))
            unc = pred["vacuity"]
        else:
            pred = predict_softmax(self.model(x))
            unc = pred["entropy"]
        prob = pred["prob_fg"]
        s = float(image_defect_score(prob, valid)[0])
        if self.score == "margin":
            u = -abs(s - self.tau)
        else:
            u = float(aggregate_qfr_floor(unc, prob, valid, self.k_floor)[0])
        h, w = img.shape[:2]
        return {"prob": prob[0, :h, :w].cpu().numpy(), "unc": unc[0, :h, :w].cpu().numpy(), "s": s, "u": u,
                "n_fg": int(((prob >= 0.5) & valid.bool()).sum()), "seconds": time.perf_counter() - start}
