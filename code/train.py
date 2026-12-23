"""Shared compact U-Net architecture. Real training: real_pilot.py."""
import torch
from torch import nn

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )

class UNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        widths = (16, 32, 64, 128)
        self.encoder = nn.ModuleList(conv_block(a, b) for a, b in zip((1, *widths), widths))
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(nn.ConvTranspose2d(a, b, 2, stride=2) for a, b in zip(widths[:0:-1], widths[-2::-1]))
        self.decoder = nn.ModuleList(conv_block(2 * width, width) for width in widths[-2::-1])
        self.head = nn.Conv2d(widths[0], num_classes, 1)

    def forward(self, images):
        skips = []
        features = images
        for block in self.encoder[:-1]:
            features = block(features)
            skips.append(features)
            features = self.pool(features)
        features = self.encoder[-1](features)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            features = block(torch.cat((up(features), skip), dim=1))
        return self.head(features)
