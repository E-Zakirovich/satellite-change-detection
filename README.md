# Satellite change detection

Detect what changed between two satellite or aerial photos of the same place.
The model takes a "before" image and an "after" image and returns a mask that
marks the changed buildings, pixel by pixel.

The whole thing is written with plain PyTorch: the network, the loss, the
metrics and the training loop. No pretrained weights and no segmentation
libraries. torchvision is used only for the data augmentation.

Possible uses: monitoring construction and infrastructure, tracking urban
growth, and checking an area after a disaster.

## Task

Binary semantic segmentation (change detection). For every pixel the model
answers one question: did a building change here, yes or no?

## Dataset

[LEVIR-CD+](https://huggingface.co/datasets/blanchon/LEVIR_CDPlus) (Hugging Face
copy: `blanchon/LEVIR_CDPlus`).

- 985 pairs of 1024 x 1024 Google Earth images (before, after) with a change mask
- 637 pairs for training, 348 for testing (the official split is kept)
- about 99% of the pixels are "no change", so accuracy is useless and the
  project uses F1 and IoU on the change class
- the license is listed as "unknown" on the dataset page, so the data is not
  included in this repository. Check the terms before you redistribute it.

## Approach

**Data pipeline** (`model/data_pipeline/`)

1. `prepare.py` decodes the `.parquet` files into `before/`, `after/` and
   `labels/` PNG images.
2. The official train set is split into train and validation **by whole image**
   (seed 42), before any patching, so overlapping patches can never leak into
   validation.
3. `patching.py` cuts 256 x 256 patches with stride 128 (50% overlap) and
   stitches predictions back with averaging.
4. `transforms.py` applies the same random rotation and flips to before, after
   and label, swaps before and after, and adds light color jitter to each photo
   on its own (training only).
5. `dataset.py` keeps every patch that contains change and a fraction of the
   empty ones, to fight the class imbalance.

**Models** (`model/model/`)

- `SiameseUNet`: one shared encoder reads both images, a fusion block joins the
  features of both images and their absolute difference at every scale, and a
  decoder with skip connections builds the change map (about 20.3M parameters).
- `EarlyFusionUNet`: the baseline. Before and after are stacked into 6 channels
  and go through a normal U-Net (about 7.8M parameters).

**Loss and metrics**

- Loss: BCE + Dice (`model/loss/loss.py`)
- Metrics: precision, recall, F1 and IoU on the change class only
  (`model/evaluation/metrics.py`)

**Evaluation** (`model/evaluation/inference.py`)

Full 1024 x 1024 images are predicted with overlapping tiles and stitched. The
threshold is chosen on the validation set and the test set is scored once.

## Project structure

```
satellite-change-detection/
├── main.py
├── README.md
├── LICENSE
├── data/                      not in git: parquet files and decoded PNGs
└── model/
    ├── configs.py             paths and all settings
    ├── train.py               training loop, test()
    ├── data_pipeline/
    │   ├── prepare.py         parquet -> PNG images
    │   ├── patching.py        cut patches, stitch predictions
    │   ├── transforms.py      augmentation and normalization
    │   └── dataset.py         split, patch list, DataLoaders
    ├── model/
    │   ├── blocks.py          ConvBlock, Fusion
    │   ├── encoder.py
    │   ├── decoder.py
    │   ├── siamese.py         SiameseUNet
    │   └── early_fusion.py    EarlyFusionUNet (baseline)
    ├── loss/
    │   └── loss.py            BCE + Dice
    └── evaluation/
        ├── metrics.py         precision, recall, F1, IoU
        └── inference.py       tiled prediction, threshold sweep
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install torch torchvision numpy pillow pyarrow
```

torchvision 0.16 or newer is required (the `transforms.v2` API).

1. Download the `.parquet` files from the dataset page and put them into `data/`.
2. Decode them into images with `Prepare` from `model/data_pipeline/prepare.py`.
   This creates `data/train/` and `data/test/`, each with `before/`, `after/`
   and `labels/`.

## Usage

Choose the model and the settings in `model/configs.py` (`model_name` is
`"siamese"` or `"early_fusion"`), then run from the project root:

```bash
python3 main.py
```

`train()` trains and saves the checkpoint with the best validation F1 into
`checkpoints/`. `test()` loads it, picks the best threshold on validation, and
prints the test scores.

For a quick check that everything works, set `epochs = 2`, `debug_steps = 5`
and `debug_images = 3` in `configs.py`.

## Results

To be filled in after training. Test set, threshold chosen on validation.

| Model | Parameters | Precision | Recall | F1 | IoU |
|---|---|---|---|---|---|
| Early fusion U-Net | 7.8M | - | - | - | - |
| Siamese U-Net | 20.3M | - | - | - | - |

Planned ablations: early fusion vs Siamese, BCE only vs BCE + Dice, with and
without color augmentation.

## Status

- [x] Data pipeline
- [x] Models, loss, metrics, tiled evaluation, training loop
- [x] Training runs and results
- [x] Example predictions
- [x] Web demo (upload two images, get the change mask)

## Credits

Dataset: LEVIR-CD+ (see the dataset page above for the source and terms).

## License

MIT. See `LICENSE`.
