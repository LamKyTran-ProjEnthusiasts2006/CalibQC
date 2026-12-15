"""Tên thư mục lượt train và cách nạp trọng số, dùng chung cho evaluate, calibrate và sản phẩm."""
from pathlib import Path

import torch

from src.model import CalibUNet


def run_name(kind, seed, lambda_max) -> str:
    """Trùng với tên thư mục scripts/runs.py tạo: lượt EDL mang lambda trong tên (có test đối chiếu)."""
    if kind == "base":
        return f"base_seed{seed}"
    return f"edl_lam{float(lambda_max)}_seed{seed}"


def load_model(run_dir, device) -> CalibUNet:
    """Nạp best_weights.pt, không tải trọng số ImageNet (đã nằm trong checkpoint)."""
    path = Path(run_dir) / "best_weights.pt"
    if not path.exists():
        raise FileNotFoundError(f"Thiếu {path}")
    model = CalibUNet(pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()
