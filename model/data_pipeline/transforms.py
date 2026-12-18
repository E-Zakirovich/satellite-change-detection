"""
transforms.py
~~~~~~~~~~~~~

With a help of that file, I will avoid iverfitting or underfitting. I will do
following operations as a augmentation -> flip the images between -a, to a or
rotate it acccording to left to right or upside down. Change the color of the
image.
"""

import random
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2
import configs as get
import numpy as np

class Transform:
    def __init__(self):

        # swap amount 
        self.swap_p = get.swap_amount

        # flip operation
        self.flip = v2.Compose(
            [
                v2.RandomHorizontalFlip(p = get.flip_amount), # flip horizontally
                v2.RandomVerticalFlip(p = get.flip_amount) # flip vertically
            ]
        )

        # edit color of the image
        self.color = v2.ColorJitter(
            brightness = get.brightness, # edit the level of brightness
            saturation = get.saturation, # saturation amout
            contrast = get.contrast # contrast as well
        )

        # change the tensor data type and normalize the image
        self.finish = v2.Compose(
            [
                v2.ToDtype(torch.float32, scale = True), # changing the tensors data type to float 32
                v2.Normalize( # normalization part. most improtant part of transformation
                    std = get.std,
                    mean = get.mean
                )
            ]
        )

    # with a help of following method, I can make pytorch tensors from actual images
    def _to_tensor(self, before, after, label) -> np.ndarray:
        before = torch.from_numpy(before).permute(2, 0, 1)
        after = torch.from_numpy(after).permute(2, 0, 1)
        label = (torch.from_numpy(after) > 0).to(torch.uint8).unsqueeze(0)
        return before, after, label

    def _rotate(self, before, after, label) -> np.ndarray:
        turns = random.randint(0, 3)
        before = torch.rot90(input = before, k = turns, dims = [1, 2])
        after = torch.rot90(input = after, k = turns, dims = [1, 2])
        label = torch.rot90(input = label, k = turns, dims = [1, 2])
        return before, after, label

    def _plain(self, tensor):
        ...

    def train(self, before, after, label):
        ...

    def evaluate(self, before, after, label):
        ...