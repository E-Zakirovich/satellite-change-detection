"""
metrics.py
~~~~~~~~~~

Scores for change detection, computed only for the change class. We do not
use accuracy: about 99% of the pixels are "no change", so a model that says
"no change" everywhere would get 99%.

The counts (TP, FP, FN) are collected over the WHOLE dataset and the scores
are calculated once at the end. Averaging the score of every batch would be
wrong, because many batches have no change at all.
"""

import torch


class Metrics:

    def __init__(self, threshold = 0.5, eps = 1e-7):
        self.threshold = threshold    # probability above it means "change"
        self.eps = eps                # avoids 0 / 0
        self.reset()

    def reset(self):
        self.tp = 0                   # predicted change, and it is a change
        self.fp = 0                   # predicted change, but it is not
        self.fn = 0                   # missed change

    # probs: probabilities (after sigmoid) in 0..1, target: 0.0 and 1.0
    @torch.no_grad()
    def update(self, probs, target):
        prediction = probs > self.threshold
        truth = target > 0.5
        self.tp += (prediction & truth).sum().item()
        self.fp += (prediction & ~truth).sum().item()
        self.fn += (~prediction & truth).sum().item()

    def compute(self):
        precision = self.tp / (self.tp + self.fp + self.eps)
        recall = self.tp / (self.tp + self.fn + self.eps)
        f1 = 2 * self.tp / (2 * self.tp + self.fp + self.fn + self.eps)
        iou = self.tp / (self.tp + self.fp + self.fn + self.eps)
        return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}
