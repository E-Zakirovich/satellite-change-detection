"""
server.py
~~~~~~~~~

Inference API for the ChangeScope web app. Run it from the REPOSITORY ROOT
(so that `model/` is importable):

    uvicorn api.server:app --host 0.0.0.0 --port 8000

POST /predict   multipart/form-data, files "before" and "after" (any image format)
                -> image/png, 8-bit grayscale, same size as the (processed) input.
                   Pixel brightness = change probability * 255 (sigmoid output).
                   The web app applies the threshold in the browser.
GET  /health    -> {"status": "ok", "model": ..., "device": ..., "checkpoint": ...}

It reuses the training code, so preprocessing cannot drift from training:
  * model classes      model.model.siamese / early_fusion
  * normalization      model.configs.mean / std  (read from configs.py)
  * tiling             model/data_pipeline/patching.py (256 tiles, stride 128, averaged);
                       the loop below mirrors model.evaluation.inference.predict, but does not
                       import it, because that would pull in the whole training data pipeline

Environment variables (all optional):
  CHECKPOINT       path to the .pt state_dict   (default: <checkpoint_dir>/<model_name>.pt)
  MODEL_NAME       "siamese" or "early_fusion"  (default: configs.model_name)
  MAX_SIDE         larger images are shrunk so the long side is <= this   (default 2048)
  MAX_UPLOAD_MB    per-file upload limit                                  (default 25)
  ALLOWED_ORIGINS  comma-separated CORS origins, "*" = any                (default "*")
"""

import importlib.util
import io
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, ImageOps

from model import configs as get
from model.model.early_fusion import EarlyFusionUNet
from model.model.siamese import SiameseUNet

# load ONLY patching.py (pure numpy). `import model.data_pipeline` would import torchvision, pandas, ...
_spec = importlib.util.spec_from_file_location("patching", ROOT / "model" / "data_pipeline" / "patching.py")
_patching = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_patching)
Patch = _patching.Patch

MODEL_NAME = os.getenv("MODEL_NAME", get.model_name)
CHECKPOINT = os.getenv("CHECKPOINT", os.path.join(get.checkpoint_dir, MODEL_NAME + ".pt"))
MAX_SIDE = int(os.getenv("MAX_SIDE", "2048"))
MAX_UPLOAD = int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024
ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


def load_model():
    if not os.path.isfile(CHECKPOINT):
        raise RuntimeError(f"Checkpoint not found: {CHECKPOINT}  (set CHECKPOINT=/path/to/{MODEL_NAME}.pt)")
    net = EarlyFusionUNet(get.channels) if MODEL_NAME == "early_fusion" else SiameseUNet(get.channels)
    net.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    return net.to(device).eval()


model = load_model()
lock = threading.Lock()          # one prediction at a time (keeps RAM/GPU use predictable)
MEAN = torch.tensor(get.mean).view(1, 3, 1, 1)
STD = torch.tensor(get.std).view(1, 3, 1, 1)

app = FastAPI(title="ChangeScope inference API")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["*"], allow_headers=["*"])


def read_image(upload: UploadFile) -> Image.Image:
    raw = upload.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, f"{upload.filename}: file is larger than {MAX_UPLOAD // 2**20} MB")
    try:
        img = Image.open(io.BytesIO(raw))
        return ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        raise HTTPException(400, f"{upload.filename}: not a readable image")


def to_tensor(img: Image.Image) -> torch.Tensor:
    """0-255 -> 0-1 -> (x - mean) / std, exactly like training. Shape (1, 3, H, W)."""
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return (x - MEAN) / STD


@torch.no_grad()
def tiled_predict(net, before, after, dev):
    """Same as model.evaluation.inference.predict: tiles -> sigmoid -> stitched average. Returns (H, W)."""
    patch, size = Patch(get.patch_size, get.stride), get.patch_size
    h, w = before.shape[2], before.shape[3]
    positions = patch.positions(h, w)
    preds = []
    for i in range(0, len(positions), get.infer_batch):
        chunk = positions[i : i + get.infer_batch]
        b = torch.cat([before[:, :, y : y + size, x : x + size] for y, x in chunk]).to(dev)
        a = torch.cat([after[:, :, y : y + size, x : x + size] for y, x in chunk]).to(dev)
        preds.extend(list(torch.sigmoid(net(b, a)).cpu().numpy()[:, 0]))
    return patch.stitch(preds, positions, h, w)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device": str(device), "checkpoint": CHECKPOINT}


@app.post("/predict")
def predict(before: UploadFile = File(...), after: UploadFile = File(...)):
    a, b = read_image(before), read_image(after)

    # both images must have the same size: the AFTER image is resized to the BEFORE image
    if b.size != a.size:
        b = b.resize(a.size, Image.BICUBIC)
    # keep the work bounded (CPU hosting is slow); a model trained on 1024 px images is fine up to 2048
    if max(a.size) > MAX_SIDE:
        s = MAX_SIDE / max(a.size)
        size = (max(1, round(a.width * s)), max(1, round(a.height * s)))
        a, b = a.resize(size, Image.BICUBIC), b.resize(size, Image.BICUBIC)

    w, h = a.size
    ta, tb = to_tensor(a), to_tensor(b)

    # the tiler needs at least one full 256 x 256 patch: pad small images, crop the result back
    size = get.patch_size
    ph, pw = max(0, size - h), max(0, size - w)
    if ph or pw:
        ta = torch.nn.functional.pad(ta, (0, pw, 0, ph), mode="reflect" if max(ph, pw) < min(h, w) else "replicate")
        tb = torch.nn.functional.pad(tb, (0, pw, 0, ph), mode="reflect" if max(ph, pw) < min(h, w) else "replicate")

    with lock:
        probs = tiled_predict(model, ta, tb, device)      # (H, W) float64 in [0, 1]

    probs = probs[:h, :w]
    png = Image.fromarray(np.clip(probs * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="L")
    buf = io.BytesIO()
    png.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")
