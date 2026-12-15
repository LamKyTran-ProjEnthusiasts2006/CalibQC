"""Thống kê cho ba so sánh chính: bootstrap hai tầng (seed và ảnh) và chỉnh Holm.

Dữ liệu một so sánh: u_a, u_b, passed có dạng [S, C, N] (seed, điều kiện, ảnh), y có dạng [N].
Thước đo: tỷ lệ lỗi còn lọt ở một ngân sách, chỉ chuyển trong nhóm PASS, trung bình trên S và C.
Hai vế dùng chung `passed` nên FP bằng nhau; chỉ khác cách xếp hạng.
"""
import math

import numpy as np


def residual_rate(y, passed, u, budget) -> float:
    """(số ảnh lỗi nằm trong PASS mà không được chuyển) / (số ảnh lỗi)."""
    y, passed, u = np.asarray(y, bool), np.asarray(passed, bool), np.asarray(u, float)
    candidates = np.flatnonzero(passed)
    n_refer = math.floor(budget * len(y) + 1e-9)
    referred = candidates[np.argsort(-u[candidates], kind="stable")[:n_refer]]
    missed = (y & passed).sum() - y[referred].sum()
    return float(missed / max(y.sum(), 1))


def _mean_rate(u, passed, y, budget, seeds, images):
    """Tỷ lệ lọt trung bình trên các seed và điều kiện đã chọn."""
    cache, total = {}, 0.0
    for s in seeds:
        if s not in cache:
            cache[s] = np.mean([residual_rate(y[images], passed[s, c, images], u[s, c, images], budget)
                                for c in range(u.shape[1])])
        total += cache[s]
    return total / len(seeds)


def two_level_bootstrap(u_a, u_b, passed, y, budget, n_boot=2000, seed=0,
                        resample_seeds=True, return_samples=False) -> dict:
    """Hiệu (a - b) của tỷ lệ lọt, khoảng tin cậy 95% và p hai phía.

    Mỗi vòng: lấy lại seed (nếu resample_seeds), lấy lại ảnh lỗi và ảnh sạch riêng để giữ tỷ lệ;
    cùng một bộ ảnh dùng cho mọi điều kiện, vì 13 bản của một ảnh không độc lập.
    resample_seeds=False là bootstrap theo ảnh, dùng cho Ensemble (chỉ có một).
    """
    u_a, u_b, passed = (np.asarray(v) for v in (u_a, u_b, passed))
    y = np.asarray(y, bool)
    S, defect, clean = u_a.shape[0], np.flatnonzero(y), np.flatnonzero(~y)
    all_seeds, all_images = list(range(S)), np.arange(len(y))
    observed = (_mean_rate(u_a, passed, y, budget, all_seeds, all_images)
                - _mean_rate(u_b, passed, y, budget, all_seeds, all_images))

    rng = np.random.default_rng(seed)
    diffs, image_samples = np.empty(n_boot), []
    for i in range(n_boot):
        seeds = list(rng.integers(0, S, S)) if resample_seeds else all_seeds
        images = np.r_[rng.choice(defect, len(defect)), rng.choice(clean, len(clean))]
        diffs[i] = (_mean_rate(u_a, passed, y, budget, seeds, images)
                    - _mean_rate(u_b, passed, y, budget, seeds, images))
        if return_samples:
            image_samples.append(images)
    p = min(1.0, 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    out = {"diff": float(observed), "lo": float(np.percentile(diffs, 2.5)),
           "hi": float(np.percentile(diffs, 97.5)), "p": float(p)}
    if return_samples:
        out["image_samples"] = image_samples
    return out


def holm(pvalues) -> list[float]:
    """Chỉnh Holm cho nhiều so sánh: p thứ i (tăng dần) nhân (m - i), giữ đơn điệu, tối đa 1."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted, running = np.empty_like(p), 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()
