"""Loss của hai mô hình, chỉ tính trên pixel có valid_mask = 1.

Baseline: cross-entropy + Dice.
EDL:      MSE kỳ vọng dưới phân phối Dirichlet + lambda * KL + Dice.

Các hàm nhận logits [B, 2, H, W], targets [B, H, W] gồm 0 và 1, valid_mask [B, H, W].
Tất cả tính ở float32 vì lgamma và digamma dễ ra NaN ở fp16.
"""
import torch
import torch.nn.functional as F


def _masked_mean(pixel_loss, valid_mask):
    """Trung bình trên pixel thật. pixel_loss, valid_mask: [B, H, W]."""
    valid = valid_mask.float()
    return (pixel_loss * valid).sum() / valid.sum().clamp(min=1)


def batch_soft_dice_loss(probs_fg, targets, valid_mask, eps=1.0):
    """1 - Dice, gộp pixel của cả batch rồi mới chia. Trả về 0 khi batch không có pixel lỗi.

    Dice của một batch toàn ảnh sạch luôn gần 0 dù dự đoán tốt, nên số hạng này không có nghĩa.
    """
    valid = valid_mask.float()
    p, y = probs_fg.float() * valid, targets.float() * valid
    intersection = (p * y).sum()
    dice = (2 * intersection + eps) / (p.sum() + y.sum() + eps)
    has_defect = (y.sum() > 0).float()
    return (1 - dice) * has_defect


def baseline_loss(logits, targets, valid_mask):
    """Cross-entropy + Dice."""
    with torch.autocast(logits.device.type, enabled=False):
        logits = logits.float()
        ce = F.cross_entropy(logits, targets.long(), reduction="none")  # [B, H, W]
        probs_fg = logits.softmax(dim=1)[:, 1]
        return _masked_mean(ce, valid_mask) + batch_soft_dice_loss(probs_fg, targets, valid_mask)


def edl_terms(logits, targets):
    """Hai số hạng EDL của từng pixel: (mse, kl), mỗi cái [B, H, W].

    e = softplus(z), alpha = e + 1, S = tổng alpha, p = alpha / S.
    """
    alpha = F.softplus(logits.float()) + 1                          # [B, 2, H, W]
    y = F.one_hot(targets.long(), 2).permute(0, 3, 1, 2).float()    # [B, 2, H, W]
    S = alpha.sum(dim=1, keepdim=True)
    p = alpha / S
    mse = ((y - p) ** 2 + p * (1 - p) / (S + 1)).sum(dim=1)

    # Bỏ bằng chứng của lớp đúng, rồi đo khoảng cách từ phần còn lại tới Dirichlet đều Dir(1, 1).
    a = y + (1 - y) * alpha
    a_sum = a.sum(dim=1, keepdim=True)
    kl = (
        torch.lgamma(a_sum.squeeze(1))
        - torch.lgamma(a).sum(dim=1)                                # -log Gamma(2) = 0 nên không ghi
        + ((a - 1) * (torch.digamma(a) - torch.digamma(a_sum))).sum(dim=1)
    )
    return mse, kl


def edl_loss(logits, targets, valid_mask, kl_weight, use_dice=True):
    """MSE + kl_weight * KL + Dice. `kl_weight` là lambda_t, tăng dần trong 10 epoch đầu."""
    with torch.autocast(logits.device.type, enabled=False):
        mse, kl = edl_terms(logits, targets)
        loss = _masked_mean(mse + kl_weight * kl, valid_mask)
        if use_dice:
            alpha = F.softplus(logits.float()) + 1
            probs_fg = alpha[:, 1] / alpha.sum(dim=1)
            loss = loss + batch_soft_dice_loss(probs_fg, targets, valid_mask)
        return loss
