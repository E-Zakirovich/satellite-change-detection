"""
configs.py
~~~~~~~~~~

With a help of this file, I am going to store all static settings and configurations
related to this whole  project. For example  the path for the whole dataset, network 
size configurations, batch sizes and so on. 
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

# train dataset
train_one = str(DATA_DIR / "train-00000-of-00005.parquet")
train_two = str(DATA_DIR / "train-00001-of-00005.parquet")
train_three = str(DATA_DIR / "train-00002-of-00005.parquet")
train_four = str(DATA_DIR / "train-00003-of-00005.parquet")
train_five = str(DATA_DIR / "train-00004-of-00005.parquet")
train_folder = str(DATA_DIR)

# test dataset
test_one = str(DATA_DIR / "test-00000-of-00003.parquet")
test_two = str(DATA_DIR / "test-00001-of-00003.parquet")
test_three = str(DATA_DIR / "test-00002-of-00003.parquet")
test_folder = str(DATA_DIR)

# settings for transforms
angle = 10
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
flip_amount = 0.5
swap_amount = 0.5
brightness = 0.1
contrast = 0.1
saturation = 0.1

seed = 42
val_size = 0.2
patch_size = 256
stride = 128
empty_keep = 0.3
batch_size = 16
val_batch_size = 1
num_workers = 2
preload = False

# model
model_name = "siamese"                   # "siamese" or "early_fusion"
channels = (32, 64, 128, 256, 512)

# training
epochs = 30
lr = 1e-3
weight_decay = 1e-4
threshold = 0.5
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
infer_batch = 16
checkpoint_dir = str(ROOT_DIR / "checkpoints")

# quick tests, None means the full run
debug_steps = None
debug_images = None