"""
encoder.py
~~~~~~~~~~

Reads one image and describes it at 5 scales. Each stage halves the height
and the width and increases the channels (32 -> 512). It returns the
features of every scale, because the decoder needs them as skip connections.
The same encoder is used for the before and the after image in the Siamese
model, and with 6 input channels in the early fusion model.
"""