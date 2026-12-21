"""
decoder.py
~~~~~~~~~~

Builds the change map back to the full size. It starts from the deepest
(smallest) features, doubles the size at each step with a transposed
convolution, and attaches the features of the same scale (skip connection)
to get the exact position of the small objects back. It returns one feature
map with the full height and width.
"""