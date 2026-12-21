"""
blocks.py
~~~~~~~~~

Small building blocks that the other files reuse. ConvBlock is two 3 x 3
convolutions, each followed by BatchNorm and ReLU. Fusion takes the before
features, the after features and their absolute difference, and mixes them
into one feature map. It does not know anything about the whole model.
"""

# load packages
import torch
import torch.nn as nn

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        # apply nnet 
        self.block = nn.Sequential(
            # convolutional layer
            nn.Conv2d(
                in_channels,  # input channels
                out_channels,  # output channels
                kernel_size = 3,  # the size of the kernel
                padding = 1,  # padding
                bias = False # bias
                ),

            # batch normalization to the data
            nn.BatchNorm2d(out_channels),

            # activation function
            nn.ReLU(inplace = True),

            # second convolutional layers
            nn.Conv2d(
                out_channels,  # input channels 
                out_channels,  # output channels 
                kernel_size = 3,  # the size of the kernel 
                padding = 1,  # padding 
                bias = False#  bias
                ),

            # batch normalization for second layer
            nn.BatchNorm2d(
                out_channels
                ),

            # activation function for second layers
            nn.ReLU(
                inplace = True
                ),
        )

    def forward(self, x):
        return self.block(x)

class Fusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mix = ConvBlock(channels * 3, channels)

    def forward(self, before, after):
        difference = torch.abs(before - after)    # big where something changed
        joined = torch.cat([before, after, difference], dim = 1)   # join along the channels
        return self.mix(joined)