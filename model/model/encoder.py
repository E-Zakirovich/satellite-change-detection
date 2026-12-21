"""
encoder.py
~~~~~~~~~~

Reads one image and describes it at 5 scales. Each stage halves the height
and the width and increases the channels (32 -> 512). It returns the
features of every scale, because the decoder needs them as skip connections.
The same encoder is used for the before and the after image in the Siamese
model, and with 6 input channels in the early fusion model.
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