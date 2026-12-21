"""
siamese.py
~~~~~~~~~~

The main model. It connects the pieces: ONE shared encoder looks at the before
and the after image, Fusion joins both feature sets at every scale, the
decoder rebuilds the full size, and a 1 x 1 convolution gives one channel of
logits (no sigmoid) with the same height and width as the input.
"""

import torch.nn as nn

from .blocks import Fusion
from .encoder import Encoder
from .decoder import Decoder


class SiameseUNet(nn.Module):

    def __init__(self, channels = (32, 64, 128, 256, 512)):
        super().__init__()
        channels = list(channels)
        self.encoder = Encoder(channels)                  # ONE encoder, used for both images
        self.fusions = nn.ModuleList([Fusion(c) for c in channels])   # one Fusion per scale
        self.decoder = Decoder(channels)
        self.head = nn.Conv2d(channels[0], 1, kernel_size = 1)        # 32 -> 1 channel

    def forward(self, before, after):
        f_before = self.encoder(before)                   # list of 5 feature maps
        f_after = self.encoder(after)                     # the same weights
        fused = [fuse(a, b) for fuse, a, b in zip(self.fusions, f_before, f_after)]
        return self.head(self.decoder(fused))             # (B, 1, H, W) logits