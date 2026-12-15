# Satellite Change Detection

Siamese deep-learning models for bitemporal satellite change detection on LEVIR-CD+, written from scratch in PyTorch.

## Repository structure

```
.
├── model/
│   ├── data/
│   ├── model/
│   ├── loss/
│   ├── evaluation/
│   └── pipeline/
├── backend/
├── frontend/
├── datasets/
├── configs/
├── notebooks/
├── tests/
├── requirements.txt
├── LICENSE
└── README.md
```

## Folders

### `model/`
All deep-learning code. Each subfolder has one responsibility.

| Folder | Purpose |
|---|---|
| `model/data/` | Data preparation and loading: converting the raw dataset to image files, cutting large images into overlapping patches, the PyTorch `Dataset`, and augmentations that are applied identically to both images and the mask. |
| `model/model/` | Network architectures: the building blocks (convolution and residual blocks), the shared encoder, the decoder with skip connections, and the full models (Siamese U-Net and the early-fusion baseline). |
| `model/loss/` | Loss functions for the heavily imbalanced change/no-change problem (BCE, Dice, and their combination). |
| `model/evaluation/` | Metrics for the change class (F1, IoU, precision, recall) and tiled inference that predicts on full-size images and stitches the patches back together. |
| `model/pipeline/` | The entry points that tie everything together: training, evaluation and prediction scripts. |

### `backend/`
The server side of the web demo: loads a trained model and serves predictions for a pair of images.

### `frontend/`
The web interface of the demo: upload a before/after pair and view the predicted change mask.

### `datasets/`
Local storage for the raw and processed dataset. Its contents are not tracked by git.

### `configs/`
One configuration file per experiment, so every result can be reproduced.

### `notebooks/`
Notebooks for running training on a hosted GPU (e.g. Colab or Kaggle).

### `tests/`
Unit tests, such as tensor-shape checks for the models and sanity checks for the metrics.

## Root files

| File | Purpose |
|---|---|
| `requirements.txt` | Python dependencies. |
| `LICENSE` | MIT License. |
| `README.md` | This file. |
