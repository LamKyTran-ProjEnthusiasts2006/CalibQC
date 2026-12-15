"""Kiểm chất lượng ảnh đầu vào của sản phẩm, trước khi đưa vào mô hình.

Bốn chỉ số tính trên ảnh xám, chỉ trên ảnh gốc (chưa đệm):
    brightness  độ sáng trung bình
    contrast    độ lệch chuẩn của độ sáng
    sharpness   phương sai của Laplacian 4 lân cận; ảnh mờ cho giá trị nhỏ
    glare       tỷ lệ pixel từ 250 trở lên
Ngưỡng là phân vị 0,5 và 99,5 của từng chỉ số trên tập Train. Ra ngoài khoảng đó thì ảnh "bất thường".
"""
import numpy as np

QUALITY_NAMES = {"brightness": "độ sáng", "contrast": "độ tương phản", "sharpness": "độ nét", "glare": "tỷ lệ chói"}
GLARE_LEVEL = 250


def quality_metrics(img) -> dict:
    """img uint8 [h, w, 3] -> dict 4 chỉ số, kiểu float."""
    gray = img.astype(np.float64).mean(axis=2)
    lap = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1])
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(lap.var()),
        "glare": float((gray >= GLARE_LEVEL).mean()),
    }


def fit_bounds(rows, low=0.5, high=99.5) -> dict:
    """rows: danh sách dict từ quality_metrics. Trả về {tên: [cận dưới, cận trên]}."""
    return {name: [float(np.percentile([r[name] for r in rows], q)) for q in (low, high)] for name in QUALITY_NAMES}


def check_quality(metrics, bounds) -> list[str]:
    """Danh sách lý do ảnh bất thường, rỗng nếu ảnh bình thường."""
    reasons = []
    for name, label in QUALITY_NAMES.items():
        lo, hi = bounds[name]
        value = metrics[name]
        if value < lo:
            reasons.append(f"{label} {value:.3g} < {lo:.3g}")
        elif value > hi:
            reasons.append(f"{label} {value:.3g} > {hi:.3g}")
    return reasons
