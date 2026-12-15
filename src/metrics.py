"""Thước đo của CalibQC.

Phần 1: thước đo cấp ảnh (numpy), dùng cho RQ2 và RQ3.
Phần 2: thước đo cấp pixel (torch), dùng cho RQ1.

Quy ước: `u` là độ bất định, càng cao càng đáng ngờ. `conf = -u`.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

# ======================================================================
# Phần 1. Cấp ảnh
# ======================================================================


def _cumulative_errors(err, conf):
    """Số ca sai cộng dồn khi nhận dần ảnh từ tự tin nhất đến kém tự tin nhất.

    Các ảnh có cùng `conf` không có thứ tự thật, nên mỗi ảnh trong nhóm hoà nhận
    tỷ lệ sai trung bình của nhóm. Nhờ vậy kết quả không phụ thuộc thứ tự đầu vào.
    """
    err = np.asarray(err, dtype=float)
    conf = np.asarray(conf, dtype=float)
    _, group, count = np.unique(-conf, return_inverse=True, return_counts=True)
    mean_err = np.bincount(group, weights=err) / count
    return np.cumsum(mean_err[np.sort(group)])


def aurc(err, conf) -> float:
    """Diện tích dưới đường Risk-Coverage: trung bình của (số sai trong k ảnh đầu) / k."""
    cum = _cumulative_errors(err, conf)
    return float(np.mean(cum / np.arange(1, len(cum) + 1)))


def augrc(err, conf) -> float:
    """Diện tích dưới đường Generalized Risk-Coverage: trung bình của (số sai trong k ảnh đầu) / N."""
    cum = _cumulative_errors(err, conf)
    return float(np.mean(cum / len(cum)))


def auroc(labels, scores) -> float:
    """Xác suất một ca dương có điểm cao hơn một ca âm, hoà tính 0,5. NaN nếu chỉ có một lớp."""
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    _, group, count = np.unique(np.asarray(scores, dtype=float), return_inverse=True, return_counts=True)
    mean_rank = np.cumsum(count) - (count - 1) / 2  # hạng trung bình của mỗi nhóm hoà
    rank_sum = mean_rank[group][labels].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _average_precision_from_counts(pos, neg) -> float:
    """AP từ số ca dương và âm của từng mức điểm, xếp từ điểm cao xuống thấp.

    AP = tổng của (phần recall tăng thêm) x (precision tại mức đó).
    """
    total_pos = pos.sum()
    if total_pos == 0:
        return math.nan
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    precision = tp / np.maximum(tp + fp, 1)
    return float(np.sum(pos / total_pos * precision))


def average_precision(labels, scores) -> float:
    """Average precision (AUPRC). NaN nếu không có ca dương."""
    labels = np.asarray(labels, dtype=float)
    _, group = np.unique(-np.asarray(scores, dtype=float), return_inverse=True)
    return _average_precision_from_counts(
        np.bincount(group, weights=labels), np.bincount(group, weights=1 - labels)
    )


def refer_in_pass(passed, u, budget: float) -> np.ndarray:
    """Chọn ảnh chuyển người kiểm: những ảnh PASS có độ bất định cao nhất.

    Số ảnh chuyển là B = min(floor(budget * N), |PASS|), với N là tổng số ảnh.
    Trả về mảng bool [N].
    """
    passed = np.asarray(passed, dtype=bool)
    u = np.asarray(u, dtype=float)
    if np.isnan(u[passed]).any():
        raise ValueError("Độ bất định có NaN trong nhóm PASS")
    # 1e-9 bù sai số số thực, ví dụ 0.29 * 100 = 28.999999999999996
    n_refer = math.floor(budget * len(passed) + 1e-9)
    candidates = np.flatnonzero(passed)
    order = np.argsort(-u[candidates], kind="stable")
    referred = np.zeros(len(passed), dtype=bool)
    referred[candidates[order[:n_refer]]] = True
    return referred


def _rate(count, total) -> float:
    return float(count / total) if total else math.nan


def compute_selective_metrics(y_true, passed, u, budgets=(0.05, 0.10, 0.20)) -> dict:
    """Đánh giá dự đoán chọn lọc cho một mô hình ở một điều kiện.

    y_true: [N] ảnh có lỗi thật hay không.
    passed: [N] quyết định PASS. Truyền từ ngoài vào để nhiều độ bất định dùng
            chung một nhóm PASS; khi đó FP bằng nhau và chỉ còn khác cách xếp hạng.
    u:      [N] độ bất định cấp ảnh.

    Luôn đọc tỷ lệ lọt cùng `pass_count` và `fp_count`: mô hình báo FAIL mọi ảnh
    cũng có tỷ lệ lọt 0%.
    """
    y_true = np.asarray(y_true, dtype=bool)
    passed = np.asarray(passed, dtype=bool)
    u = np.asarray(u, dtype=float)
    fn = y_true & passed
    fp = ~y_true & ~passed
    tp = y_true & ~passed
    n_defect, n_fn = int(y_true.sum()), int(fn.sum())

    out = {
        "pass_count": int(passed.sum()),
        "fp_count": int(fp.sum()),
        "fn_count": n_fn,
        "fn_rate_before": _rate(n_fn, n_defect),
        "fpr": _rate(fp.sum(), (~y_true).sum()),
        # Trong nhóm PASS, "sai" nghĩa là bỏ sót lỗi.
        "failure_auroc_pass": auroc(fn[passed], u[passed]),
        "failure_auroc_all": auroc(fn | fp, u),
        "aurc": aurc(fn | fp, -u),
        "augrc": augrc(fn | fp, -u),
        "in_pass": {},
        "all_images": {},
    }
    for budget in budgets:
        referred = refer_in_pass(passed, u, budget)
        caught = int((fn & referred).sum())
        out["in_pass"][budget] = {
            "referred_count": int(referred.sum()),
            "residual_fn_count": n_fn - caught,
            "residual_fn_rate": _rate(n_fn - caught, n_defect),
            "fn_caught_in_pass_rate": _rate(caught, n_fn),
        }
        # Bảng phụ: xếp hạng trên toàn bộ ảnh, kể cả ảnh đã FAIL.
        referred = refer_in_pass(np.ones_like(passed), u, budget)
        caught = int((fn & referred).sum())
        out["all_images"][budget] = {
            "referred_count": int(referred.sum()),
            "residual_fn_count": n_fn - caught,
            "residual_fn_rate": _rate(n_fn - caught, n_defect),
            # Phần ngân sách tốn cho ảnh lỗi mô hình đã bắt đúng.
            "wasted_on_tp_rate": _rate((tp & referred).sum(), referred.sum()),
        }
    return out


# ======================================================================
# Phần 2. Cấp pixel
# ======================================================================

LOGIT_MAX = 20.0  # sigmoid(20) = 1 - 2e-9, đủ rộng cho xác suất float32


def compute_ece(probs, targets, mask, n_bins: int = 15) -> float:
    """ECE của xác suất lỗi p trên các pixel có mask = 1.

    Chia p thành `n_bins` ô đều nhau. ECE là trung bình có trọng số của
    |p trung bình - tỷ lệ pixel lỗi thật| trong từng ô.
    probs, targets, mask: cùng kích thước [B, H, W].
    """
    keep = mask.bool()
    p, y = probs[keep].double(), targets[keep].double()
    bins = (p * n_bins).long().clamp(max=n_bins - 1)
    sum_p = torch.bincount(bins, weights=p, minlength=n_bins)
    sum_y = torch.bincount(bins, weights=y, minlength=n_bins)
    return float((sum_p - sum_y).abs().sum() / len(p))


def get_defect_band_mask(targets, valid_mask, radius: int = 15) -> torch.Tensor:
    """Vùng lỗi thật nở thêm `radius` pixel mỗi phía (ô vuông), cắt theo valid_mask.

    targets, valid_mask: [B, H, W]. Trả về bool [B, H, W]. Ảnh sạch cho dải rỗng.
    """
    defect = (targets * valid_mask).float().unsqueeze(1)
    dilated = F.max_pool2d(defect, kernel_size=2 * radius + 1, stride=1, padding=radius)
    return (dilated.squeeze(1) > 0) & valid_mask.bool()


def pixel_histogram(probs, targets, mask, n_bins: int = 10_000) -> torch.Tensor:
    """Đếm pixel theo logit của p. Trả về int64 [2, n_bins]: hàng 0 là nền, hàng 1 là lỗi.

    Cộng histogram của các batch lại là được histogram của cả tập, nên không cần
    lưu bản đồ xác suất. Chia ô theo logit vì phần lớn p của nền nằm sát 0.
    """
    keep = mask.bool()
    logit = torch.logit(probs[keep].double()).clamp(-LOGIT_MAX, LOGIT_MAX)
    bins = ((logit + LOGIT_MAX) / (2 * LOGIT_MAX) * n_bins).long().clamp(max=n_bins - 1)
    label = (targets[keep] > 0.5).long()
    return torch.bincount(label * n_bins + bins, minlength=2 * n_bins).reshape(2, n_bins)


def metrics_from_histogram(hist, ece_bins: int = 15, temperature: float = 1.0) -> dict:
    """Tính pixel-AUPRC, ECE, NLL, Brier từ histogram, coi mọi p trong ô bằng p ở giữa ô.

    Với Baseline, logit của p chính là z1 - z0, nên Temperature Scaling chỉ là chia tâm ô cho T.
    Histogram phải lấy từ softmax với T = 1.
    """
    hist = hist.cpu().numpy().astype(float)
    neg, pos = hist
    n_bins, total = hist.shape[1], hist.sum()
    logit = ((np.arange(n_bins) + 0.5) / n_bins * 2 * LOGIT_MAX - LOGIT_MAX) / temperature
    p = 1 / (1 + np.exp(-logit))
    q = 1 / (1 + np.exp(logit))  # 1 - p, tính riêng để không mất chính xác khi p sát 1

    ece_bin = np.minimum((p * ece_bins).astype(int), ece_bins - 1)
    gap = np.bincount(ece_bin, weights=(neg + pos) * p - pos, minlength=ece_bins)
    return {
        "auprc": _average_precision_from_counts(pos[::-1], neg[::-1]),
        "ece": float(np.abs(gap).sum() / total),
        "nll": float(-(pos * np.log(p) + neg * np.log(q)).sum() / total),
        "brier": float((pos * q**2 + neg * p**2).sum() / total),
    }
