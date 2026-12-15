"""Test cho src/model.py và src/losses.py."""
import pytest
import torch
from torch import nn

from src.losses import baseline_loss, batch_soft_dice_loss, edl_loss, edl_terms
from src.model import CalibUNet, enable_mc_dropout


# ======================================================================
# Mô hình
# ======================================================================

@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return CalibUNet(pretrained=False)


@pytest.fixture
def small_x():
    """Ảnh nhỏ 64x64 để test nhanh. Mạng nhận mọi kích thước chia hết cho 32."""
    return torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(1))


def test_output_has_input_size_and_two_channels(model):
    model.eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 672, 256)).shape == (1, 2, 672, 256)


def test_parameter_count_matches_the_plan(model):
    assert sum(p.numel() for p in model.parameters()) / 1e6 == pytest.approx(24.45, abs=0.01)


def test_decoder_uses_groupnorm_and_encoder_keeps_batchnorm(model):
    encoder = [m for m in model.encoder.modules()]
    decoder = [m for m in model.decoder.modules()]
    assert any(isinstance(m, nn.BatchNorm2d) for m in encoder)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in decoder)
    assert sum(isinstance(m, nn.GroupNorm) for m in decoder) == 10  # 5 khối, mỗi khối 2 lớp


def test_dropout_sits_at_three_deep_positions(model, small_x):
    """Sau layer4 (512 kênh), decoder 1 (256), decoder 2 (128)."""
    seen = []
    drops = [m for m in model.modules() if isinstance(m, nn.Dropout2d)]
    hooks = [m.register_forward_hook(lambda _, i, __: seen.append(tuple(i[0].shape[1:]))) for m in drops]
    with torch.no_grad():
        model.eval()(small_x)
    for h in hooks:
        h.remove()
    assert seen == [(512, 2, 2), (256, 4, 4), (128, 8, 8)]
    assert {m.p for m in drops} == {0.2}


def test_eval_is_deterministic(model, small_x):
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(small_x), model(small_x))


def test_enable_mc_dropout_only_turns_on_dropout(model, small_x):
    model.train()
    enable_mc_dropout(model)
    for m in model.modules():
        if isinstance(m, nn.Dropout2d):
            assert m.training
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            assert not m.training
    stats = [b.clone() for b in model.buffers()]
    with torch.no_grad():
        assert not torch.equal(model(small_x), model(small_x))
    assert all(torch.equal(a, b) for a, b in zip(stats, model.buffers()))  # thống kê BatchNorm không đổi


def test_repeating_only_the_decoder_equals_full_mc_passes(model, small_x):
    """Dropout đầu tiên đứng sau encoder, nên chạy encoder một lần là đủ cho cả 15 lượt."""
    enable_mc_dropout(model)
    with torch.no_grad():
        torch.manual_seed(3)
        full = torch.stack([model(small_x) for _ in range(4)])
        torch.manual_seed(3)
        features = model.encode(small_x)
        fast = torch.stack([model.decode(features) for _ in range(4)])
    assert torch.equal(full, fast)


def test_every_parameter_receives_gradient(model, small_x):
    """Tầng bị nối sót sẽ không có gradient."""
    model.train().zero_grad()
    model(small_x).square().mean().backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


# ======================================================================
# Loss
# ======================================================================

def _pixel(bg, fg, label):
    """Một ảnh 1x1 với cặp logit cho trước."""
    logits = torch.tensor([bg, fg], dtype=torch.float32).view(1, 2, 1, 1)
    return logits, torch.tensor([[[label]]]), torch.ones(1, 1, 1, dtype=torch.uint8)


@pytest.mark.parametrize(
    "bg, fg, label, mse, kl",
    [
        (-50.0, 98.0, 1, 0.0004, 0.0),     # đúng và chắc
        (-50.0, 98.0, 0, 1.9604, 3.6052),  # sai mà chắc
        (-50.0, -50.0, 0, 0.6667, 0.0),    # không có bằng chứng
    ],
)
def test_edl_terms_hand_values(bg, fg, label, mse, kl):
    logits, y, _ = _pixel(bg, fg, label)
    got_mse, got_kl = edl_terms(logits, y)
    assert got_mse.item() == pytest.approx(mse, abs=1e-4)
    assert got_kl.item() == pytest.approx(kl, abs=1e-4)


def test_edl_loss_combines_terms():
    logits, y, valid = _pixel(-50.0, 98.0, 0)
    assert edl_loss(logits, y, valid, kl_weight=0.0).item() == pytest.approx(1.9604, abs=1e-4)
    assert edl_loss(logits, y, valid, kl_weight=0.5).item() == pytest.approx(1.9604 + 1.8026, abs=1e-4)
    logits, y, valid = _pixel(-50.0, 98.0, 1)
    without = edl_loss(logits, y, valid, kl_weight=1.0, use_dice=False).item()
    with_dice = edl_loss(logits, y, valid, kl_weight=1.0).item()
    # Dice: 1 - (2 * 0,99 + 1) / (0,99 + 1 + 1)
    assert with_dice - without == pytest.approx(1 - 2.98 / 2.99, abs=1e-4)


def test_dice_hand_value():
    p = torch.tensor([[[0.8, 0.2]], [[0.0, 0.0]]])
    y = torch.tensor([[[1, 0]], [[0, 0]]])
    # Trên cả batch: giao 0,8; tổng p 1,0; tổng y 1. 1 - (2*0,8 + 1) / (1 + 1 + 1)
    assert batch_soft_dice_loss(p, y, torch.ones_like(y)).item() == pytest.approx(1 - 2.6 / 3)


def test_dice_is_zero_when_batch_has_no_defect():
    p = torch.full((2, 4, 4), 0.7, requires_grad=True)
    loss = batch_soft_dice_loss(p, torch.zeros(2, 4, 4, dtype=torch.long), torch.ones(2, 4, 4))
    assert loss.item() == 0.0
    loss.backward()  # vẫn phải gọi được backward


def test_baseline_loss_is_cross_entropy_plus_dice():
    logits, y, valid = _pixel(0.0, 0.0, 1)
    # CE = ln 2; Dice = 1 - (2 * 0,5 + 1) / (0,5 + 1 + 1)
    assert baseline_loss(logits, y, valid).item() == pytest.approx(0.693147 + 0.2, abs=1e-5)


LOSSES = {
    "base": baseline_loss,
    "edl": lambda z, y, v: edl_loss(z, y, v, kl_weight=1.0),
}


@pytest.mark.parametrize("name", LOSSES)
def test_padding_never_changes_loss_or_gradient(name):
    g = torch.Generator().manual_seed(0)
    z = torch.randn(2, 2, 8, 8, generator=g)
    y = (torch.rand(2, 8, 8, generator=g) > 0.7).long()
    valid = torch.ones(2, 8, 8, dtype=torch.uint8)
    valid[:, 6:] = 0
    z2, y2 = z.clone(), y.clone()
    z2[:, :, 6:], y2[:, 6:] = 40.0, 1
    z.requires_grad_(), z2.requires_grad_()
    a, b = LOSSES[name](z, y, valid), LOSSES[name](z2, y2, valid)
    assert a.item() == pytest.approx(b.item(), rel=1e-6)
    b.backward()
    assert z2.grad[:, :, 6:].abs().max() == 0


@pytest.mark.parametrize("name", LOSSES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_extreme_logits_stay_finite(name, dtype):
    """Autocast đưa vào logit fp16; loss phải tự đổi về float32."""
    z = torch.tensor([[[[-50.0, 50.0]], [[50.0, -50.0]]]]).repeat(2, 1, 1, 1).to(dtype).requires_grad_()
    y = torch.tensor([[[0, 1]], [[1, 0]]])
    loss = LOSSES[name](z, y, torch.ones(2, 1, 2))
    loss.backward()
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all()


@pytest.mark.parametrize("name", LOSSES)
def test_loss_is_computed_in_float32_under_autocast(name):
    z = torch.randn(1, 2, 4, 4)
    y = torch.zeros(1, 4, 4, dtype=torch.long)
    y[0, 0, 0] = 1
    plain = LOSSES[name](z, y, torch.ones(1, 4, 4))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        inside = LOSSES[name](z, y, torch.ones(1, 4, 4))
    assert inside.dtype == torch.float32 and inside.item() == plain.item()


@pytest.mark.parametrize("name", LOSSES)
def test_gradient_descent_on_logits_recovers_the_mask(name):
    """Loss phải kéo dự đoán về đúng nhãn, không chỉ nhỏ đi."""
    y = torch.zeros(1, 16, 16, dtype=torch.long)
    y[0, 4:8, 4:8] = 1
    z = torch.zeros(1, 2, 16, 16, requires_grad=True)
    opt = torch.optim.Adam([z], lr=0.2)
    for _ in range(150):
        opt.zero_grad()
        LOSSES[name](z, y, torch.ones(1, 16, 16)).backward()
        opt.step()
    assert torch.equal(z.argmax(1), y)
