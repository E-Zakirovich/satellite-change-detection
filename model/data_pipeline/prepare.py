"""
prepare.py
~~~~~~~~~~

I will use this file once, but it helps a lot for whole project. With a help 
of parquet library, i will make a decode encoded setilate images.
"""

# load packages
import configs as get
import io
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

class Prepare:

    def __init__(self):
        # new variable for each dataset
        self.train_paths = [get.train_one,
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
            before = table["image1"][element].as_py()["bytes"] # the image before changes
            after = table["image2"][element].as_py()["bytes"] # the image after changes
            mask = table["mask"][element].as_py()["bytes"] # the label

            if "test" in path:
                self.name_for_test += 1
                # send those three images to storage
                self.__store_data(
                    destination = destination, # the location that actually image goes
                    label = self.name_for_test, # the name of the image
                    img_1 = before, # the image before changes
                    img_2 = after, # the image after changes
                    img_3 = mask # the label
                    )


            self.name_for_train += 1

            # send those three images to storage
            self.__store_data(
                    destination = destination, # the location that actually image goes
                    label = self.name_for_test, # the name of the image
                    img_1 = before, # the image before changes
                    img_2 = after, # the image after changes
                    img_3 = mask # the label
                    )

    def __store_data(
            self, 
            destination : str, 
            label : int, 
            img_1 : Image.Image, 
            img_2 : Image.Image,
            img_3 : Image.Image
            ) -> None:
        ...

    def make_dataset(self):
        self.__read_data(self.train_paths[0], get.train_folder)
        # for path in self.train_paths:
        #     print(path)
        #     self.__read_data(path = path, destination = get.train_folder)
        #     print("done \n")

        # for path in self.test_paths:
        #             print(path)
        #             self.__read_data(path = path, destination = get.test_folder)
        #             print("done \n")
