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

        self.items = self._make_items()
        if preload:
            for name in names:
                self.cache[name] = self._read(name)

        def _open(self, kind, name, mode): # it will open the image and converts it into numpy file
            with Image.open(os.path.join(self.folder, kind, name)) as image:
                return np.array(image.convert(mode))

        def _read(self, name): # it will read the actual image with a help of self._open method
            before = self._open("before", name, "RGB") # the image that taken be4
            after = self._open("after", name, "RGB") # current image
            label = self._open("labels", name, "L") # the label
            return before, after, label # return the result

        def _load(self, name): # it will load the image with a help of _read,
            if name in self.cache: # if it is inside of cache, it will return the image
                return self.cache[name]
            return self._read(name) # read the data

        def _load_label(self, name): # it will read labels of the images (train data)
            if name in self.cache: # first read the cashe, if the label is inside, it will return it
                return self.cache[name][2]
            return self._open("labels", name, "L") # otherwise get the labels 

        def _make_items(self): # list of (image name, y, x). One item = one sample
            if not self.train:
                return [(name, 0, 0) for name in self.names]    # whole image

            rng = random.Random(get.seed)
            items = []
            for name in self.names:
                label = self._load_label(name)
                for y, x in self.patch.positions(label.shape[0], label.shape[1]):
                    has_change = (self.patch.cut(label, y, x) > 0).any()
                    # keep every patch with change, and only a part of the empty ones
                    if has_change or rng.random() < get.empty_keep:
                        items.append((name, y, x))
            return items

        def __len__(self): # total number of data items
            return len(self.items)

        def __getitem__(self, index): # it will return train, val and test data
            name, y, x = self.items[index]
            before, after, label = self._load(name)

            if self.train:
                # the SAME y, x for all three, then augmentation
                before = self.patch.cut(before, y, x)
                after = self.patch.cut(after, y, x)
                label = self.patch.cut(label, y, x)
                return self.transform.train(before, after, label)

            return self.transform.evaluate(before, after, label)

        # change dataset class is finished 

class DataPipeline:

    def __init__(self):

        self.train_folder = os.path.join(get.train_folder, "train")
        self.test_folder = os.path.join(get.test_folder, "test")

    def _list_names(self, path : str) -> np.ndarray: # it will return all names
        names = os.listdir(os.path.join(path, "labels")) # get the names with a help of listdir folder
        names = [n for n in names if n.endswith(".png")] # and then get only .png images. because i need only images and all images 100% ends with .png. Becuase I decded all images from .parquet
        return sorted(names, key = lambda n: int(n.split(".")[0])) # sort them

    def _split(self):  # split the actual dataset
        names = self._list_names(self.train_folder) # get the names with a help of _list_names method
        random.Random(get.seed).shuffle(names) # shuffle the names with manual seed
        cut = int(len(names) * get.val_size)  # generate split value
        return names[cut:], names[:cut] # split it directly and return it to the model

    def _loader(self, dataset, batch_size, shuffle):
        generator = torch.Generator()
        generator.manual_seed(get.seed)
        return DataLoader(
            dataset,
            batch_size = batch_size,
            shuffle = shuffle,
            drop_last = shuffle,
            num_workers = get.num_workers,
            pin_memory = torch.cuda.is_available(),
            persistent_workers = get.num_workers > 0,
            generator = generator,
        )

    # load the dataset and then return it to main file
    def load(self):
        train_names, val_names = self._split() # get the name of the test + val data, and split it at the same time
        test_names = self._list_names(self.test_folder) # get the name of files for test dataset as well

        # get the data with a help of ChangeDataset
        train_set = ChangeDataset(self.train_folder, train_names, True, get.preload)
        val_set = ChangeDataset(self.train_folder, val_names, False, False)
        test_set = ChangeDataset(self.test_folder, test_names, False, False)

        # load the dataset and return it
        train_loader = self._loader(train_set, get.batch_size, True)
        val_loader = self._loader(val_set, get.val_batch_size, False)
        test_loader = self._loader(test_set, get.val_batch_size, False)
        return train_loader, val_loader, test_loader
