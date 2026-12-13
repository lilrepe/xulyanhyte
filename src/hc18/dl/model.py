"""U-Net with a torchvision ResNet-34 encoder (same layout as segmentation_models_pytorch's
``Unet("resnet34")``: 24.4 M parameters at decoder channels 256-128-64-32-16).

Written out here instead of importing smp so that Colab needs no extra install.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def conv_bn_relu(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)
    )


class DecoderBlock(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv1 = conv_bn_relu(cin + cskip, cout)
        self.conv2 = conv_bn_relu(cout, cout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(x))


class UNetResNet(nn.Module):
    """Input (B, 1, H, W) in [0, 1], H and W multiples of 32. Output logits (B, 1, H, W)."""

    def __init__(self, encoder: str = "resnet34", pretrained: bool = True,
                 decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16)):  # fmt: skip
        super().__init__()
        import torchvision

        if encoder != "resnet34":
            raise ValueError(f"only resnet34 is implemented, got {encoder}")
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=weights)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # 1/2, 64 ch
        self.pool = r.maxpool
        self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])  # 1/4 .. 1/32
        skips = [256, 128, 64, 64, 0]  # layer3, layer2, layer1, stem, none
        cin = [512, *decoder_channels[:-1]]
        self.decoder = nn.ModuleList(
            DecoderBlock(i, s, o) for i, s, o in zip(cin, skips, decoder_channels, strict=True)
        )
        self.head = nn.Conv2d(decoder_channels[-1], 1, 3, padding=1)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std  # gray -> 3 channels, ImageNet norm
        s1 = self.stem(x)
        feats = [s1]
        y = self.pool(s1)
        for layer in self.layers:
            y = layer(y)
            feats.append(y)
        skips = [feats[3], feats[2], feats[1], feats[0], None]
        y = feats[4]
        for block, skip in zip(self.decoder, skips, strict=True):
            y = block(y, skip)
        return self.head(y)


def build_model(cfg) -> UNetResNet:
    m = cfg.model
    return UNetResNet(m.encoder, bool(m.pretrained), tuple(m.decoder_channels))
