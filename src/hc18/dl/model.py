"""U-Net with a torchvision ResNet-34 encoder (same layout as segmentation_models_pytorch's
``Unet("resnet34")``: 24.4 M parameters at decoder channels 256-128-64-32-16).

Written out here instead of importing smp so that Colab needs no extra install.

Options (all off by default, so the default network is unchanged; docs/DE_XUAT_CAI_TIEN.md):
- ``aux_levelset``: a second output channel for the level-set regression loss.
- ``coordconv``: two extra input channels with the x and y coordinate in [-1, 1]. The stem
  gets two input filters initialised at zero, so training starts from the ImageNet network.
- ``film_ps``: FiLM at the bottleneck, conditioned on log(mm per network pixel), i.e. on the
  zoom the sonographer chose. The last layer starts at zero (identity modulation).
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


class FiLM(nn.Module):
    """Per-channel scale and shift from one scalar (log mm per pixel); identity at start."""

    REF_MM = 0.2  # typical mm per network pixel, centres the input

    def __init__(self, channels: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, 2 * channels))  # fmt: skip
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, x: torch.Tensor, mm_per_px: torch.Tensor) -> torch.Tensor:
        z = torch.log(mm_per_px.float() / self.REF_MM).view(-1, 1).to(x.dtype)
        gamma, beta = self.net(z).chunk(2, dim=1)
        return x * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]


class UNetResNet(nn.Module):
    """Input (B, 1, H, W) in [0, 1], H and W multiples of 32. Output logits (B, 1 + aux, H, W):
    channel 0 is the head, channel 1 (only with ``aux_levelset``) the level function."""

    def __init__(self, encoder: str = "resnet34", pretrained: bool = True,
                 decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16),
                 aux_levelset: bool = False, coordconv: bool = False,
                 film_ps: bool = False):  # fmt: skip
        super().__init__()
        import torchvision

        if encoder != "resnet34":
            raise ValueError(f"only resnet34 is implemented, got {encoder}")
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=weights)
        self.coordconv = coordconv
        if coordconv:  # 3 image channels + x + y; new filters start at zero
            conv = nn.Conv2d(5, 64, 7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                conv.weight.zero_()
                conv.weight[:, :3] = r.conv1.weight
            r.conv1 = conv
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # 1/2, 64 ch
        self.pool = r.maxpool
        self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])  # 1/4 .. 1/32
        skips = [256, 128, 64, 64, 0]  # layer3, layer2, layer1, stem, none
        cin = [512, *decoder_channels[:-1]]
        self.decoder = nn.ModuleList(
            DecoderBlock(i, s, o) for i, s, o in zip(cin, skips, decoder_channels, strict=True)
        )
        self.head = nn.Conv2d(decoder_channels[-1], 2 if aux_levelset else 1, 3, padding=1)
        self.film = FiLM(512) if film_ps else None
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor, mm_per_px: torch.Tensor | None = None) -> torch.Tensor:
        """``mm_per_px`` (B,): mm per network pixel, needed only with ``film_ps``."""
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std  # gray -> 3 channels, ImageNet norm
        if self.coordconv:
            b, _, h, w = x.shape
            gy, gx = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype),
                                    torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype),
                                    indexing="ij")  # fmt: skip
            x = torch.cat([x, gx.expand(b, 1, h, w), gy.expand(b, 1, h, w)], dim=1)
        s1 = self.stem(x)
        feats = [s1]
        y = self.pool(s1)
        for layer in self.layers:
            y = layer(y)
            feats.append(y)
        skips = [feats[3], feats[2], feats[1], feats[0], None]
        y = feats[4]
        if self.film is not None:
            if mm_per_px is None:
                raise ValueError("model.film_ps needs mm_per_px in forward()")
            y = self.film(y, mm_per_px)
        for block, skip in zip(self.decoder, skips, strict=True):
            y = block(y, skip)
        return self.head(y)


def build_model(cfg) -> UNetResNet:
    m = cfg.model
    return UNetResNet(m.encoder, bool(m.pretrained), tuple(m.decoder_channels),
                      aux_levelset=bool(getattr(m, "aux_levelset", False)),
                      coordconv=bool(getattr(m, "coordconv", False)),
                      film_ps=bool(getattr(m, "film_ps", False)))  # fmt: skip
