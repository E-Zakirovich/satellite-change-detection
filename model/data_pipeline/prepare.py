"""
prepare.py
~~~~~~~~~~

I will use this file once, but it helps a lot for whole project. With a help 
of parquet library, i will make a decode encoded setilate images.
"""

# load packages
from model import configs as get
import io
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from pathlib import Path

class Prepare:

    def __init__(self):
        # new variable for each dataset
        self.train_paths = [
            get.train_one,
            get.train_two,
            get.train_three,
            get.train_four,
            get.train_five
            ]
        
        self.test_paths = [
            get.test_one,
            get.test_two,
            get.test_three
        ]

        self.name_for_train = 0
        self.name_for_test = 0



    # with a help of this method I can read the .parquet files
    def __read_data(self, path : str, destination : str) -> None:

        table = pq.read_table(path) # Read the Parquet file
        length = len(table) # get the total number of images

        for element in range(length):

            # following three variables are going to be the actual images for the dataset
            before = Image.open(io.BytesIO(table["image1"][element].as_py()["bytes"])) # the image before changes
            after = Image.open(io.BytesIO(table["image2"][element].as_py()["bytes"])) # the image after changes
            mask = Image.open(io.BytesIO(table["mask"][element].as_py()["bytes"])) # the label

            np_mask = np.array(mask)
            if np_mask.max() == 1:
                mask = Image.fromarray((np_mask * 255).astype(np.uint8))

            if "test" in path:
                self.name_for_test += 1
                # send those three images to storage
                self.__store_data(
                    destination = destination, # the location that actually image goes
                    label = self.name_for_test, # the name of the image
                    img_1 = before, # the image before changes
                    img_2 = after, # the image after changes
                    img_3 = mask, # the label
                    type = False # it is test file
                    )
            else:
                self.name_for_train += 1

                # send those three images to storage
                self.__store_data(
                        destination = destination, # the location that actually image goes
                        label = self.name_for_train, # the name of the image
                        img_1 = before, # the image before changes
                        img_2 = after, # the image after changes
                        img_3 = mask, # the label
                        type = True # it is train file
                        )

    # with a help of this method, I can store all images one by one
    def __store_data(
            self, 
            destination : str, # destination
            label : int,  # the label
            img_1 : Image.Image, # the image before changes
            img_2 : Image.Image, # the image after changes
            img_3 : Image.Image, # the label
            type : bool # it is train file
            ) -> None:

        name = f"{label}.png" # the name of the image
        base_dir = Path(destination) # base dir

        # choose the type of the folder according to path
        if type:
            location = base_dir / "train"
        else:
            location = base_dir / "test"

        # storing the images
        img_1.save(location / "before" / name)
        img_2.save(location / "after" / name)
        img_3.save(location / "labels" / name)


    # main method that helps us to decode all
    def make_dataset(self):

        # for train files
        for path in self.train_paths:
            print(path)
            self.__read_data(path = path, destination = get.train_folder)
            print("done \n")

        # for test files
        for path in self.test_paths:
                    print(path)
                    self.__read_data(path = path, destination = get.test_folder)
                    print("done \n")
