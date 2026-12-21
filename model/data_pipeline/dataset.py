"""
datasets.py
~~~~~~~~~~~

This file where actual  data flows to artificial models. It will read the prepared
images, then uses patching file in order to decrease the actual size of the image.
Then, uses transfrms file in order to avoid underfitting or overfitting. Flipping, 
rotation, changing the size of the image operations are used.
"""
import os
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from patching import Patch
from transforms import Transform
import configs as get

class ChangeDataset(Dataset):

    def __init__(self, folder, names, train, preload):

        self.folder = folder          # path to the folder
        self.names = names            # the name of the folders at self.folder
        self.train = train            # status for train, it will be bool
        self.patch = Patch(get.patch_size, get.stride) # change the size of the image
        self.transform = Transform()  # another class is imported here, in order ot change the size of the image without loosing the quality og the image

        # i better store that images inside of cashes, decode the image is slow, thanks cashes, all of them faster
        self.cache = {}
        if preload:
            for name in names:
                self.cache[name] = self._read(name)

class DataPipeline:

    def __init__(self):

        self.train_folder = ...
        self.validation_folder = ...

    def _list_names(self, path : str) -> np.ndarray:
        ...

    def _split(self): 
        ...

    def _loader(self):
        ...

    def load(self):
        ...
