# ChangeScope inference API

Small FastAPI server that loads your trained checkpoint and serves the web app.
It sits **inside the repository** (`api/` next to `model/`) and reuses the training code,
so the preprocessing always matches training (`mean`/`std` are read from `model/configs.py`).

## Run locally
From the **repository root**:

```bash
pip install -r api/requirements.txt          # torch, fastapi, uvicorn, pillow, numpy, python-multipart
uvicorn api.server:app --port 8000
```

It expects `checkpoints/siamese.pt` (what `train.py` saves). Otherwise:

```bash
CHECKPOINT=/path/to/siamese.pt uvicorn api.server:app --port 8000
MODEL_NAME=early_fusion CHECKPOINT=checkpoints/early_fusion.pt uvicorn api.server:app --port 8000
```

Check it: <http://localhost:8000/health>

## Connect the web app
In the React project create `.env`:

```
VITE_API_URL=http://localhost:8000/predict
```

then `npm run dev`. The badge in the app changes from "Demo mode" to "Live model".
(After `npm run build` / on Vercel, set `VITE_API_URL` in the project environment variables and redeploy.)

## API
`POST /predict` — multipart form, files `before` and `after`.
Returns an 8-bit grayscale PNG (same size as the input): brightness = sigmoid probability × 255.
The web app applies the threshold itself (slider), so the best validation threshold from `test()`
can be set as `VITE_DEFAULT_THRESHOLD` (e.g. `0.4`).

Behaviour: images of different size -> the after image is resized to the before image;
images smaller than 256 px are padded; the long side is limited to `MAX_SIDE` (default 2048).

## Settings (environment variables)
`CHECKPOINT`, `MODEL_NAME`, `MAX_SIDE`, `MAX_UPLOAD_MB` (25), `ALLOWED_ORIGINS` (default `*`;
set it to your Vercel URL in production, e.g. `https://my-app.vercel.app`).

## Hosting (Vercel cannot run PyTorch)
Host the API on a service that runs Docker: Hugging Face Spaces (Docker, free CPU), Render, Railway, Fly.io…
Build from the repository root with the checkpoint in `checkpoints/`:

```bash
docker build -f api/Dockerfile -t changescope-api .
docker run -p 7860:7860 changescope-api
```

Speed: a full 1024 x 1024 pair is 49 tiles; about 15 s on a plain CPU, about 1 s on a GPU.
