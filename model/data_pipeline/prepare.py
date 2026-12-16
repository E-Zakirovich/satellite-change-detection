"""
prepare.py
~~~~~~~~~~

I will use this file once, but it helps a lot for whole project. With a help 
of parquet library, i will make a decode encoded setilate images.
"""

# load packages
import parquet
import configs as get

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

    def __read_data(self, path : str, destination : str) -> None:
        self.__store_data(destination = destination)
        ...

    def __store_data(self, destination : str) -> None:
        ...

    def make_dataset(self):
        for path in self.train_paths:
            print(path)
            self.__read_data(path = path, destination = get.train_folder)
            print("done \n")

        for path in self.test_paths:
                    print(path)
                    self.__read_data(path = path, destination = get.test_folder)
                    print("done \n")
