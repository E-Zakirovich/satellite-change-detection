"""
early_fusion.py
~~~~~~~~~~~~~~~

The baseline. Before and after are stacked into 6 channels and go through a
normal U-Net (encoder, decoder, 1 x 1 head). It has the same forward(before,
after) as the Siamese model, so the training loop can use either one. Its
score is the one the Siamese model has to beat.
"""

import torch
import torch.nn as nn

from .encoder import Encoder
from .decoder import Decoder


class EarlyFusionUNet(nn.Module):

    def __init__(self, channels = (32, 64, 128, 256, 512)):
        super().__init__()
        channels = list(channels)
        self.encoder = Encoder(channels, in_channels = 6)     # before + after = 6 channels
        self.decoder = Decoder(channels)
        self.head = nn.Conv2d(channels[0], 1, kernel_size = 1)

    def forward(self, before, after):
        x = torch.cat([before, after], dim = 1)               # (B, 6, H, W)
        return self.head(self.decoder(self.encoder(x)))       # (B, 1, H, W) logits