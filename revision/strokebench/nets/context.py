"""Networks for the E1 context ladder (PROTOCOL.md, amendment 2026-11-26, second entry).

R0 (VoxelNet) sees one voxel (2 mm): a stack of 1x1x1 convolutions with batch normalisation.
The 2-5 stage rungs are nnU-Net's own PlainConvUNet with batch normalisation, configured in
strokebench.extend_plans; they need no class of their own.

Batch normalisation uses running statistics at inference, so no layer sees beyond the
network's receptive field (instance normalisation would pool statistics over the whole patch).
"""
from typing import Sequence

import torch
from torch import nn

from strokebench.nets.omnimamba import _SupervisionFlag


class VoxelNet(nn.Module):
    def __init__(self, input_channels: int, num_classes: int, widths: Sequence[int] = (32, 64, 64, 32),
                 deep_supervision: bool = False):
        super().__init__()
        if deep_supervision:
            raise ValueError("VoxelNet has a single resolution; train it with a NoDS trainer")
        layers, c = [], input_channels
        for w in widths:
            layers += [nn.Conv3d(c, w, kernel_size=1), nn.BatchNorm3d(w), nn.LeakyReLU(inplace=True)]
            c = w
        layers.append(nn.Conv3d(c, num_classes, kernel_size=1))
        self.net = nn.Sequential(*layers)
        self.decoder = _SupervisionFlag()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
