"""
patching.py
~~~~~~~~~~~

With a help of this file, I will cut the big images (1024x1024) into small
overlapping patches (256x256) and, later, stitch the predicted patches back
into one full-size image. Nothing is resized, every pixel keeps its detail.
"""

import numpy as np


class Patch:

    def __init__(self, patch_size : int = 256, stride : int = 128) -> None:
        self.patch_size = patch_size
        self.stride = stride


    # start positions of the patches along ONE axis (height or width)
    def _axis_positions(self, length : int) -> list:

        # the image is not bigger than one patch: a single patch at 0
        if length <= self.patch_size:
            return [0]

        last = length - self.patch_size                 # the biggest start that still fits
        starts = list(range(0, last, self.stride))      # 0, stride, 2*stride, ... (always < last)
        starts.append(last)                             # the final patch touches the border
        return starts


    # all (y, x) top-left corners: rows first, columns second
    def positions(self, height : int, width : int) -> list:
        ys = self._axis_positions(height)
        xs = self._axis_positions(width)
        return [(y, x) for y in ys for x in xs]


    # cut one patch; works for color images (H, W, 3) and masks (H, W)
    def cut(self, image : np.ndarray, y : int, x : int) -> np.ndarray:
        return image[y : y + self.patch_size, x : x + self.patch_size]


    # glue predictions (each patch_size x patch_size) back into one (height, width) map
    def stitch(self, predictions : list, positions : list, height : int, width : int) -> np.ndarray:

        total = np.zeros((height, width), dtype = np.float64)   # sum of all predictions
        count = np.zeros((height, width), dtype = np.float64)   # how many patches covered each pixel

        for prediction, (y, x) in zip(predictions, positions):
            total[y : y + self.patch_size, x : x + self.patch_size] += prediction
            count[y : y + self.patch_size, x : x + self.patch_size] += 1

        return total / count    # average where patches overlap