"""
train.py
~~~~~~~~

Training loop. One epoch = train on all patches, then validate on the whole
validation images with tiled prediction. The checkpoint with the best
validation F1 is saved. test() loads it, chooses the threshold on the
validation data, and scores the test data once.
"""

import os
import torch

from model import configs as get
from model.data_pipeline import DataPipeline
from model.model.siamese import SiameseUNet
from model.model.early_fusion import EarlyFusionUNet
from model.loss.loss import BCEDiceLoss
from model.evaluation.inference import evaluate, sweep
from tqdm import tqdm


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model():
    if get.model_name == "early_fusion":
        return EarlyFusionUNet(get.channels)
    return SiameseUNet(get.channels)


def checkpoint_path():
    os.makedirs(get.checkpoint_dir, exist_ok = True)
    return os.path.join(get.checkpoint_dir, get.model_name + ".pt")


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total = 0.0
    steps = 0
    bar = tqdm(loader, desc = "train", leave = False)
    for step, (before, after, label) in enumerate(bar):
        if get.debug_steps and step >= get.debug_steps:
            break
        before, after, label = before.to(device), after.to(device), label.to(device)

        logits = model(before, after)
        loss = loss_fn(logits, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total += loss.item()
        steps += 1
        bar.set_postfix(loss = f"{loss.item():.4f}")
    return total / max(steps, 1)


def train():
    device = get_device()
    print("device:", device, "| model:", get.model_name)

    train_loader, val_loader, _ = DataPipeline().load()
    model = build_model().to(device)
    loss_fn = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr = get.lr, weight_decay = get.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max