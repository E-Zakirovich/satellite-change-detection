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
        ...

    def _to_tensor(self, before, after, label) -> np.ndarray:
        return before, after, label

    def _rotate(self, before, after, label) -> np.ndarray:
        return before, after, label

    def _plain(self, tensor):
        ...

    def train(self, before, after, label):
        ...

    def evaluate(self, before, after, label):
        ...