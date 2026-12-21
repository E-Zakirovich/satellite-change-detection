"""
early_fusion.py
~~~~~~~~~~~~~~~

The baseline. Before and after are stacked into 6 channels and go through a
normal U-Net (encoder, decoder, 1 x 1 head). It has the same forward(before,
after) as the Siamese model, so the training loop can use either one. Its
score is the one the Siamese model has to beat.
"""

# load packages and classess
import torch.nn as nn
from .blocks import ConvBlock

class Encoder(nn.Module):
    def __init__(self, channels, in_channels = 3):
        super().__init__()
        self.stages = nn.ModuleList()      # a plain list would not register the layers
        previous = in_channels
        for c in channels:
            self.stages.append(ConvBlock(previous, c))
            previous = c
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        features = []
        for i, stage in enumerate(self.stages):
            if i > 0:
                x = self.pool(x)           # the first stage works on the full size
            x = stage(x)
            features.append(x)
        return features