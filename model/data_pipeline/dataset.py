"""
datasets.py
~~~~~~~~~~~

This file where actual  data flows to artificial models. It will read the prepared
images, then uses patching file in order to decrease the actual size of the image.
Then, uses transfrms file in order to avoid underfitting or overfitting. Flipping, 
rotation, changing the size of the image operations are used.
"""

class DataPipeline:

    def __init__(self):
        ...