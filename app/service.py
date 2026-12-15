"""Ghép các bước của trạm kiểm tra: chất lượng ảnh -> mô hình -> quyết định -> nhật ký -> ảnh bản đồ."""
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image

from app.simulator import stream
from src.dataset import SPLIT_FILE
from src.decision import choose_theta, decide, threshold_at_fpr
from src.quality import check_quality, fit_bounds, quality_metrics

BUDGETS = ("0.05", "0.1", "0.2")


def _heatmap(values, cmap, vmax=None):
    v = values / (vmax if vmax else max(float(values.max()), 1e-6))
    return Image.fromarray((colormaps[cmap](np.clip(v, 0, 1))[..., :3] * 255).astype(np.uint8))


class InspectionService:
    def __init__(self, predictor, quality_bounds, store, maps_dir, budget="0.1"):
        self.predictor, self.quality_bounds, self.store = predictor, quality_bounds, store
        self.maps_dir, self.budget = Path(maps_dir), budget
        self.maps_dir.mkdir(parents=True, exist_ok=True)

    @property
    def theta(self):
        return self.predictor.theta[self.budget]

    def map_path(self, inspection_id, kind):
        return self.maps_dir / f"{inspection_id}_{kind}.png"

    def process(self, img, image_id, source, shift="clean", severity=0, true_label=None) -> dict:
        pad = self.predictor.pad_size
        if img.shape[0] > pad[0] or img.shape[1] > pad[1]:
            raise ValueError(f"Ảnh {image_id} cỡ {img.shape[:2]} lớn hơn khung {pad} của mô hình")
        quality = quality_metrics(img)
        reasons = check_quality(quality, self.quality_bounds)
        out = self.predictor.predict(img)
        decision = decide(out["s"], self.predictor.tau, out["u"], self.theta, reasons)
        record = {"source": source, "image_id": image_id, "shift": shift, "severity": severity,
                  "method": self.predictor.method, "s": out["s"], "tau": self.predictor.tau, "u": out["u"],
                  "theta": self.theta, **quality, "abnormal": int(bool(reasons)), "decision": decision.label,
                  "reason": decision.reason, "seconds": out["seconds"], "true_label": true_label}
        record["id"] = self.store.add(record)
        Image.fromarray(img).save(self.map_path(record["id"], "img"))
        _heatmap(out["prob"], "inferno", vmax=1.0).save(self.map_path(record["id"], "prob"))
        _heatmap(out["unc"], "viridis").save(self.map_path(record["id"], "unc"))
        return record


def quick_calibrate(predictor, root, split_file=SPLIT_FILE, n_val=40, n_train=60) -> dict:
    """Ngưỡng TẠM khi chưa có locked_params.json: tau, theta trên n_val ảnh Val, chất lượng trên n_train ảnh Train.

    Chỉ để xem thử giao diện. Kết quả thật phải dùng cấu hình khoá ở Mốc 3.
    """
    kw = {"split_file": split_file, "pad_size": predictor.pad_size}
    outs = [(predictor.predict(img), label) for _, img, label in stream(root, "val", limit=n_val, **kw)]
    s = np.array([o["s"] for o, _ in outs])
    labels = np.array([lbl for _, lbl in outs])
    predictor.tau = threshold_at_fpr(s[labels == 0], 0.05)
    u = -np.abs(s - predictor.tau) if predictor.score == "margin" else np.array([o["u"] for o, _ in outs])
    passed = s < predictor.tau
    predictor.theta = {b: choose_theta(u[passed], len(s), float(b)) for b in BUDGETS}
    train = [img for _, img, _ in stream(root, "train", limit=n_train, **kw)]
    bounds = fit_bounds([quality_metrics(img) for img in train])
    return {"tau": predictor.tau, "theta": predictor.theta, "quality_bounds": bounds}
