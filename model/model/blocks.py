"""
blocks.py
~~~~~~~~~

Small building blocks that the other files reuse. ConvBlock is two 3 x 3
convolutions, each followed by BatchNorm and ReLU. Fusion takes the before
features, the after features and their absolute difference, and mixes them
into one feature map. It does not know anything about the whole model.
"""