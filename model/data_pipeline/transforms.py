"""
transforms.py
~~~~~~~~~~~~~

With a help of that file, I will avoid iverfitting or underfitting. I will do
following operations as a augmentation -> flip the images between -a, to a or
rotate it acccording to left to right or upside down. Change the color of the
image.
"""

from torchvision import transforms
import configs as get

class Transform:
    def __init__(self):
        # transform method for validation train
        self.train_transform = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p = get.flip_amount), # random flip horizontally in order to avoid underfitting or overfitting
                transforms.RandomVerticalFlip(p = get.flip_amount), # random vertical flip in order to avoid underfitting or overfitting
                transforms.ToTensor(), # make a tensor from actual images
                transforms.Normalize( # normalize images
                    mean = get.mean,
                    std = get.std
                )
            ]
        )