"""
loss.py
~~~~~~~

BCE + Dice loss for change detection.

Both parts get logits (the model output, no sigmoid) and the label as floats
0.0 and 1.0, shape (B, 1, H, W). BCE looks at every pixel on its own. Dice
looks at how well the changed area as a whole is covered, so a model cannot
win by saying "no change" everywhere (about 99% of the pixels are no change).
"""

import torch
import torch.nn as nn


class DiceLoss(nn.Module):

    def __init__(self, smooth = 1.0):
        super().__init__()
        self.smooth = smooth      # avoids 0 / 0 when a batch has no change at all

    def forward(self, logits, target):
        probs = torch.sigmoid(logits)
        intersection = (probs * target).sum()
        total = probs.sum() + target.sum()
        dice = (2 * intersection + self.smooth) / (total + self.smooth)
        return 1 - dice


class BCEDiceLoss(nn.Module):

    def __init__(self, bce_weight = 1.0, dice_weight = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()     # sigmoid + BCE in one stable operation
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        return self.bce_weight * self.bce(logits, target) + self.dice_weight * self.dice(logits, target)
