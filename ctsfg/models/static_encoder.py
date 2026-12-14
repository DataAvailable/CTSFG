"""Static-appearance branch: CNN encoder operating on U-Net-cropped,
Gabor-enhanced RGB frames (paper Sec. II-A)."""
from __future__ import annotations

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet18Encoder(nn.Module):
    """ResNet-18 trunk (~11.2M parameters) with a projection to ``out_dim``."""

    def __init__(self, out_dim: int = 768, in_ch: int = 3, dropout: float = 0.4):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, out_dim)

    def _make_layer(self, planes: int, blocks: int, stride: int):
        layers = []
        for s in [stride] + [1] * (blocks - 1):
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(self.dropout(x))


class CompactCNNEncoder(nn.Module):
    """Small CNN used by the CPU-scale configuration."""

    def __init__(self, out_dim: int = 128, width: int = 32, in_ch: int = 3,
                 dropout: float = 0.3):
        super().__init__()
        channels = [width, width * 2, width * 4, width * 8]
        layers = []
        prev = in_ch
        for ch in channels:
            layers += [
                nn.Conv2d(prev, ch, 3, 1, 1, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(ch, ch, 3, 2, 1, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
            ]
            prev = ch
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(prev, out_dim)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(self.dropout(x))


def build_static_encoder(arch: str, out_dim: int, width: int = 32,
                         dropout: float = 0.4) -> nn.Module:
    if arch == "resnet18":
        return ResNet18Encoder(out_dim=out_dim, dropout=dropout)
    if arch == "compact":
        return CompactCNNEncoder(out_dim=out_dim, width=width, dropout=dropout)
    raise ValueError(f"Unknown static encoder {arch!r}")
