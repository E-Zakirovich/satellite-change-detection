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

    def forward(self, x):
        ...