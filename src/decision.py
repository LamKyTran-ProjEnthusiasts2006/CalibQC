"""Quy tắc quyết định của sản phẩm và các ngưỡng chọn trên Val.

    FAIL    nếu s >= tau
    REVIEW  nếu s < tau và (u >= theta hoặc ảnh bất thường)
    PASS    còn lại
REVIEW chỉ lấy từ phía PASS, vì lỗi nguy hiểm nhất là sản phẩm lỗi được cho qua.
"""
import math
from typing import NamedTuple

import numpy as np

# Hai so sánh chính có thể đổi cấu hình sản phẩm (mục 6 của kế hoạch). Hiệu = tỷ lệ lọt của
# độ bất định trừ tỷ lệ lọt của Margin, nên âm nghĩa là độ bất định bắt được nhiều lỗi hơn.
PRODUCT_CANDIDATES = {
    "mc_vs_margin": {"method": "mc_dropout", "score": "qfr_entropy"},
    "vacuity_vs_margin": {"method": "edl", "score": "qfr_vacuity"},
}
PRODUCT_DEFAULT = {"method": "softmax", "score": "margin"}


class Decision(NamedTuple):
    label: str   # "PASS", "FAIL" hoặc "REVIEW"
    reason: str


def decide(s, tau, u, theta, quality_reasons) -> Decision:
    if s >= tau:
        return Decision("FAIL", f"điểm lỗi s = {s:.3f} ≥ τ = {tau:.3f}")
    head = f"s = {s:.3f} < τ = {tau:.3f}"
    if quality_reasons:
        return Decision("REVIEW", f"{head}; ảnh bất thường: {', '.join(quality_reasons)}")
    if u >= theta:
        return Decision("REVIEW", f"{head}; độ bất định u = {u:.3f} ≥ θ = {theta:.3f}")
    return Decision("PASS", f"{head}; u = {u:.3f} < θ = {theta:.3f}")


def threshold_at_fpr(s_clean, fpr) -> float:
    """tau nhỏ nhất sao cho số ảnh sạch có s >= tau không vượt floor(fpr * n)."""
    s_desc = np.sort(np.asarray(s_clean, dtype=float))[::-1]
    k = math.floor(fpr * len(s_desc) + 1e-9)
    if k >= len(s_desc):
        return -math.inf
    return float(np.nextafter(s_desc[k], math.inf))  # nhỉnh hơn ảnh thứ k+1, nên ảnh đó PASS


def choose_theta(u_pass, n_total, budget) -> float:
    """theta để khoảng `budget * n_total` ảnh PASS bị chuyển kiểm. Hoà ở ngưỡng có thể chuyển nhiều hơn."""
    u_desc = np.sort(np.asarray(u_pass, dtype=float))[::-1]
    k = math.floor(budget * n_total + 1e-9)
    if k == 0:
        return math.inf
    if k >= len(u_desc):
        return -math.inf
    return float(u_desc[k - 1])


def apply_product_rule(comparisons, alpha=0.05) -> dict:
    """comparisons: {tên: (hiệu, p đã chỉnh Holm)}. Chọn độ bất định nếu nó tốt hơn Margin có ý nghĩa."""
    winners = [(diff, name) for name, (diff, p) in comparisons.items()
               if name in PRODUCT_CANDIDATES and p < alpha and diff < 0]
    if not winners:
        return {**PRODUCT_DEFAULT, "reason": "độ bất định không tốt hơn Margin có ý nghĩa; dùng cách rẻ nhất"}
    diff, name = min(winners)
    return {**PRODUCT_CANDIDATES[name], "reason": f"{name}: hiệu {diff:+.4f}, có ý nghĩa sau Holm"}
