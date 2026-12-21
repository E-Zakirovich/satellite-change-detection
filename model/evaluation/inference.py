"""
inference.py
~~~~~~~~~~~~

Prediction on the FULL 1024 x 1024 images with tiles. Each image is cut into
256 x 256 patches (stride 128, so they overlap), the model predicts every
patch, and the predictions are stitched back with averaging in the overlaps.
The threshold is applied by Metrics, after the stitching.

Used for the validation after every epoch and for the final test score.
"""

import torch

from model import configs as get
from model.data_pipeline.patching import Patch
from model.evaluation.metrics import Metrics
from tqdm import tqdm

# before, after: (1, 3, H, W) normalized tensors. Returns (H, W) numpy probabilities
@torch.no_grad()
def predict(model, before, after, device):
    model.eval()
    patch = Patch(get.patch_size, get.stride)
    size = get.patch_size
    height, width = before.shape[2], before.shape[3]

    positions = patch.positions(height, width)
    predictions = []
    for i in range(0, len(positions), get.infer_batch):
        chunk = positions[i : i + get.infer_batch]
        b = torch.cat([before[:, :, y : y + size, x : x + size] for y, x in chunk]).to(device)
        a = torch.cat([after[:, :, y : y + size, x : x + size] for y, x in chunk]).to(device)
        probs = torch.sigmoid(model(b, a)).cpu().numpy()[:, 0]      # (n, size, size)
        predictions.extend(list(probs))

    return patch.stitch(predictions, positions, height, width)


# F1, IoU, precision, recall on a whole loader (batch size 1, whole images)
def evaluate(model, loader, device, threshold = 0.5, max_images = None):
    metrics = Metrics(threshold)
    for i, (before, after, label) in enumerate(tqdm(loader, desc = "val", leave = False)):
        if max_images and i >= max_images:
            break
        probs = predict(model, before, after, device)
        metrics.update(torch.from_numpy(probs), label[0, 0])
    return metrics.compute()


# try several thresholds on ONE pass over the loader, return the best one by F1
def sweep(model, loader, device, thresholds, max_images = None):
    all_metrics = [Metrics(t) for t in thresholds]
    for i, (before, after, label) in enumerate(tqdm(loader, desc = "val", leave = False)):
        if max_images and i >= max_images:
            break
        probs = torch.from_numpy(predict(model, before, after, device))
        for metrics in all_metrics:
            metrics.update(probs, label[0, 0])

    results = [(t, m.compute()) for t, m in zip(thresholds, all_metrics)]
    best = max(results, key = lambda r: r[1]["f1"])
    return best[0], results
