"""
siamese.py
~~~~~~~~~~

The main model. It connects the pieces: ONE shared encoder looks at the before
and the after image, Fusion joins both feature sets at every scale, the
decoder rebuilds the full size, and a 1 x 1 convolution gives one channel of
logits (no sigmoid) with the same height and width as the input.
"""