"""Độ bất định cấp pixel của 5 phương pháp và cách gộp thành một điểm cho mỗi ảnh.

Quy ước: độ bất định càng cao càng đáng ngờ. Bản đồ có dạng [B, H, W], điểm cấp ảnh [B].

Phương pháp            Hàm
Softmax                predict_softmax(logits)
Temperature Scaling    predict_softmax(logits, temperature=T)
MC-Dropout             predict_from_samples(mc_dropout_samples(model, x))
Deep Ensemble          predict_from_samples(xác suất của 5 mô hình xếp chồng)
EDL                    predict_edl(logits)
"""
import torch
import torch.nn.functional as F

from src.model import enable_mc_dropout

MC_PASSES = 15


# ======================================================================
# Phần 1. Bản đồ pixel
# ======================================================================

def binary_entropy(p):
    """H(p) = -p ln p - (1 - p) ln(1 - p), đơn vị nat. Bằng 0 tại p = 0 và p = 1."""
    return -torch.special.xlogy(p, p) - torch.special.xlog1py(1 - p, -p)


def predict_softmax(logits, temperature=1.0):
    """logits [B, 2, H, W]. Temperature Scaling chia logit cho T trước softmax."""
    prob_fg = (logits.float() / temperature).softmax(dim=1)[:, 1]
    return {"prob_fg": prob_fg, "entropy": binary_entropy(prob_fg)}


def predict_edl(logits):
    """Vacuity = 2 / S: bằng 1 khi không có bằng chứng nào, tiến về 0 khi có nhiều bằng chứng."""
    alpha = F.softplus(logits.float()) + 1  # [B, 2, H, W]
    S = alpha.sum(dim=1)                    # [B, H, W]
    prob_fg = alpha[:, 1] / S
    return {"prob_fg": prob_fg, "vacuity": 2 / S, "entropy": binary_entropy(prob_fg)}


def predict_from_samples(samples):
    """samples [T, B, H, W]: xác suất lỗi của T lượt MC-Dropout hoặc T mô hình ensemble.

    entropy của xác suất trung bình là bất định tổng. Trừ đi entropy trung bình của từng
    lượt còn lại mutual information, tức phần các lượt không đồng ý với nhau.
    """
    prob_fg = samples.mean(dim=0)
    entropy = binary_entropy(prob_fg)
    mutual_info = (entropy - binary_entropy(samples).mean(dim=0)).clamp(min=0)
    return {"prob_fg": prob_fg, "entropy": entropy, "mutual_info": mutual_info}


@torch.no_grad()
def mc_dropout_samples(model, x, n_passes=MC_PASSES):
    """Xác suất lỗi của `n_passes` lượt có dropout, [T, B, H, W]. Để model ở chế độ MC khi xong.

    Encoder không có dropout nên cho cùng kết quả ở mọi lượt; chỉ cần chạy nó một lần.
    """
    enable_mc_dropout(model)
    features = model.encode(x)
    return torch.stack([predict_softmax(model.decode(features))["prob_fg"] for _ in range(n_passes)])


# ======================================================================
# Phần 2. Điểm cấp ảnh
# ======================================================================

def image_defect_score(prob_fg, valid_mask, kernel_size=5):
    """Điểm lỗi s: xác suất lớn nhất sau khi làm mượt trung bình, để một pixel lẻ không quyết định.

    Mỗi cửa sổ chia cho số pixel thật trong nó, nên lỗi sát mép ảnh không bị vùng đệm kéo thấp.
    """
    valid = valid_mask.float()
    p = torch.where(valid > 0, prob_fg.float(), 0.0)
    pad = kernel_size // 2
    total = F.avg_pool2d(p[:, None], kernel_size, stride=1, padding=pad)
    count = F.avg_pool2d(valid[:, None], kernel_size, stride=1, padding=pad)
    smooth = (total / count.clamp(min=1e-6)).squeeze(1)
    return torch.where(valid > 0, smooth, 0.0).flatten(1).amax(dim=1)


def aggregate_qfr_floor(u_map, prob_fg, valid_mask, k_floor):
    """QFR có sàn: trung bình max(n_fg, K) pixel bất định nhất, n_fg là số pixel có p >= 0,5.

    Không có sàn K thì ảnh bị sót lỗi hoàn toàn (n_fg = 0) không có điểm, mà đó lại là ảnh cần bắt.
    """
    scores = []
    for u, p, valid in zip(u_map, prob_fg, valid_mask.bool()):
        u, p = u[valid], p[valid]  # [số pixel thật]
        k = min(max(int((p >= 0.5).sum()), k_floor), len(u))
        scores.append(u.topk(k).values.mean())
    return torch.stack(scores)


def aggregate_plm(u_map, valid_mask, kernel_size=16):
    """Trung bình lớn nhất của một cửa sổ vuông nằm trọn trong ảnh thật."""
    valid = valid_mask.float()
    u = torch.where(valid > 0, u_map.float(), 0.0)
    mean = F.avg_pool2d(u[:, None], kernel_size, stride=1)
    inside = -F.max_pool2d(-valid[:, None], kernel_size, stride=1) > 0
    return torch.where(inside, mean, 0.0).flatten(1).amax(dim=1)


def margin_score(s, tau):
    """-|s - tau|: cao nhất ở sát ngưỡng. Trong nhóm PASS, xếp theo điểm này chính là hạ tau."""
    return -(s - tau).abs()
