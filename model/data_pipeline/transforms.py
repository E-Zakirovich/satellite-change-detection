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

class Transform:
    def __init__(self):
        ...