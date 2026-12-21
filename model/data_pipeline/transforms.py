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
from model import configs as get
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

    # with a help of this method, I can rotate images
    def _rotate(self, before, after, label) -> np.ndarray:
        turns = random.randint(0, 3)
        before = torch.rot90(input = before, k = turns, dims = [1, 2])
        after = torch.rot90(input = after, k = turns, dims = [1, 2])
        label = torch.rot90(input = label, k = turns, dims = [1, 2])
        return before, after, label

    # tv_tensors.Image -> normal tensor
    def _plain(self, tensor):
        return tensor.as_subclass(torch.Tensor)

    # augmentation and normalization for train dataset
    def train(self, before, after, label):
        before, after, label = self._to_tensor(before = before, after = after, label = label) # make the tensor first in torch format
        before, after, label = self._rotate(before, after, label) # rotate images

        # i need to mention that which one is actual data and which one is label
        before = tv_tensors.Image(before)
        after = tv_tensors.Image(after)
        label = tv_tensors.Image(label)

        before, after, label = self._rotate(before, after, label)

        # i wanna swap some images like a, b = b, a
        if random.random() < self.swap_p:
            before, after = after, before

        # i wanna touch to the colors as well. 
        before = self.finish(self.color(before))
        after = self.finish(self.color(after))

        # better return the result
        return self._plain(before), self._plain(after), self._plain(label).float()

    # augmentation and normalization codes for val + test data
    def evaluate(self, before, after, label):
        before, after, label = self._to_tensor(before, after, label)

        before = self.finish(tv_tensors.Image(before))
        after = self.finish(tv_tensors.Image(after))

        return self._plain(before), self._plain(after), label.float()