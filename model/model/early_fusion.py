"""
early_fusion.py
~~~~~~~~~~~~~~~

The baseline. Before and after are stacked into 6 channels and go through a
normal U-Net (encoder, decoder, 1 x 1 head). It has the same forward(before,
after) as the Siamese model, so the training loop can use either one. Its
score is the one the Siamese model has to beat.
"""

