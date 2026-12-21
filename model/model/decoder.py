"""
decoder.py
~~~~~~~~~~

Builds the change map back to the full size. It starts from the deepest
(smallest) features, doubles the size at each step with a transposed
convolution, and attaches the features of the same scale (skip connection)
to get the exact position of the small objects back. It returns one feature
map with the full height and width.
"""

import torch
import torch.nn as nn

from .blocks import ConvBlock


class Decoder(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.up = nn.ModuleList()
        self.blocks = nn.ModuleList()
        # going from the deepest stage up: 512 -> 256, 256 -> 128, ...
        for i in range(len(channels) - 1, 0, -1):
            self.up.append(nn.ConvTranspose2d(channels[i], channels[i - 1], kernel_size = 2, stride = 2))
            self.blocks.append(ConvBlock(channels[i - 1] * 2, channels[i - 1]))   # x 2 because of the skip

    def forward(self, features):
        x = features[-1]                                   # the deepest, the smallest
        for up, block, skip in zip(self.up, self.blocks, reversed(features[:-1])):
            x = up(x)                                      # twice bigger
            x = block(torch.cat([skip, x], dim = 1))       # skip connection, then mix
        return x