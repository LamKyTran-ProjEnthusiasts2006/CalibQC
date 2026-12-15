"""CalibUNet: U-Net với encoder ResNet-34 và decoder GroupNorm 5 tầng.

Baseline và EDL dùng chung kiến trúc này, chỉ khác hàm loss.
Kích thước ghi trong chú thích là với đầu vào 672x256.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34

DROPOUT = 0.2


class Encoder(nn.Module):
    """ResNet-34 bỏ phần phân loại. Trả về 5 mức đặc trưng, từ nông đến sâu."""

    def __init__(self, pretrained):
        super().__init__()
        net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.layer1, self.layer2 = net.layer1, net.layer2
        self.layer3, self.layer4 = net.layer3, net.layer4

    def forward(self, x):                # x:  [B,   3, 672, 256]
        f0 = self.stem(x)                # f0: [B,  64, 336, 128]
        f1 = self.layer1(self.pool(f0))  # f1: [B,  64, 168,  64]
        f2 = self.layer2(f1)             # f2: [B, 128,  84,  32]
        f3 = self.layer3(f2)             # f3: [B, 256,  42,  16]
        f4 = self.layer4(f3)             # f4: [B, 512,  21,   8]
        return f0, f1, f2, f3, f4


class DecoderBlock(nn.Module):
    """Phóng to x2, nối skip, rồi hai lần Conv 3x3 + GroupNorm + ReLU."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class Decoder(nn.Module):
    """Năm khối decoder. Dropout2d đứng ở ba vị trí sâu nhất."""

    def __init__(self):
        super().__init__()
        self.drop0 = nn.Dropout2d(DROPOUT)      # sau layer4
        self.block1 = DecoderBlock(512, 256, 256)
        self.drop1 = nn.Dropout2d(DROPOUT)
        self.block2 = DecoderBlock(256, 128, 128)
        self.drop2 = nn.Dropout2d(DROPOUT)
        self.block3 = DecoderBlock(128, 64, 64)
        self.block4 = DecoderBlock(64, 64, 32)
        self.block5 = DecoderBlock(32, 0, 32)   # không có skip; thiếu khối này đầu ra chỉ 336x128
        self.head = nn.Conv2d(32, 2, 1)

    def forward(self, features):
        f0, f1, f2, f3, f4 = features
        x = self.drop1(self.block1(self.drop0(f4), f3))  # [B, 256,  42,  16]
        x = self.drop2(self.block2(x, f2))               # [B, 128,  84,  32]
        x = self.block3(x, f1)                           # [B,  64, 168,  64]
        x = self.block4(x, f0)                           # [B,  32, 336, 128]
        x = self.block5(x)                               # [B,  32, 672, 256]
        return self.head(x)                              # [B,   2, 672, 256]


class CalibUNet(nn.Module):
    """x [B, 3, H, W] -> logits [B, 2, H, W], kênh 0 là nền, kênh 1 là lỗi. H, W chia hết cho 32."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = Encoder(pretrained)
        self.decoder = Decoder()

    def encode(self, x):
        return self.encoder(x)

    def decode(self, features):
        """Mọi lớp dropout nằm ở đây, nên MC-Dropout chỉ cần lặp lại hàm này."""
        return self.decoder(features)

    def forward(self, x):
        return self.decode(self.encode(x))


def enable_mc_dropout(model) -> None:
    """Bật dropout lúc suy luận, giữ BatchNorm ở chế độ eval để không đổi thống kê đã học."""
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout2d):
            module.train()
