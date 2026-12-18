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

    def __init__(self):
        ...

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
