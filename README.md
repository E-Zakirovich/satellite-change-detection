# ChangeScope: web app for satellite change detection

A small web app that shows the Siamese U-Net change detection model in action.
Upload a **before** and an **after** satellite image of the same place, and the app
highlights the changed buildings on the after image.

- **Frontend:** React + Vite (`frontend/`), a landing page with examples and a demo page.
- **Backend:** FastAPI (`backend/`), loads the trained checkpoint and returns a change map.
- **Model:** the Siamese U-Net from `model/`, trained from scratch on LEVIR-CD+.

## How it works

1. The user uploads two images in the browser.
2. The frontend sends them to `POST /predict`.
3. The backend normalizes the images with the same mean and std as training
   (read from `model/configs.py`), cuts them into 256 x 256 tiles with stride 128,
   runs the model, applies `sigmoid`, and stitches the tiles back with averaging.
4. The backend returns a grayscale PNG. Brightness is the change probability.
5. The frontend applies the threshold (a slider) and draws the mask in pink on the
   after image, with a before/after slider, the share of changed area, and the number
   of change regions.

## Project structure

```
satellite-change-detection/
├── backend/
│   ├── server.py            FastAPI inference server
│   ├── requirements.txt
│   ├── Dockerfile
│   └── README.md
├── frontend/
│   ├── src/                 React app (landing page, demo page, viewer)
│   ├── public/examples/     example images for the landing page
│   ├── .env.example
│   └── package.json
├── model/                   network, data pipeline, training, evaluation
├── checkpoints/             siamese.pt (not in git)
└── data/                    dataset (not in git)
```

## Run it locally

You need Python 3.10+ and Node.js 20.19+ (or 22.12+). Use two terminals.

**1. Weights.** Put your trained weights at `checkpoints/siamese.pt`
(the file that `train.py` saves). They are not stored in git.

**2. Backend** (from the repository root):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
python -m uvicorn backend.server:app --port 8000
```

Check it at <http://localhost:8000/health>. It should show `"status": "ok"`.

To use another checkpoint:

```bash
CHECKPOINT=/path/to/siamese.pt python -m uvicorn backend.server:app --port 8000
```

**3. Frontend** (second terminal):

```bash
cd frontend
npm install
cp .env.example .env      # then set VITE_API_URL, see below
npm run dev
```

Open <http://localhost:5173>. The badge at the top right shows **Live model** when the
backend is connected, and **Demo mode** when `VITE_API_URL` is empty.

## Settings

Frontend (`frontend/.env`, restart `npm run dev` after changing it):

| Variable | Meaning | Example |
|---|---|---|
| `VITE_API_URL` | Address of the backend `/predict` endpoint. Empty = demo mode with a placeholder predictor. | `http://localhost:8000/predict` |
| `VITE_DEFAULT_THRESHOLD` | Starting value of the threshold slider. Use the best value from the validation sweep. | `0.5` |

Backend (environment variables, all optional):

| Variable | Meaning | Default |
|---|---|---|
| `CHECKPOINT` | Path to the `.pt` file | `checkpoints/<model_name>.pt` |
| `MODEL_NAME` | `siamese` or `early_fusion` | `configs.model_name` |
| `MAX_SIDE` | Longer side of larger images is shrunk to this | `2048` |
| `MAX_UPLOAD_MB` | Upload limit per file | `25` |
| `ALLOWED_ORIGINS` | CORS origins, comma separated | `*` |

## API

`GET /health` returns the model name, device and checkpoint path.

`POST /predict` takes `multipart/form-data` with two image files, `before` and `after`.
It returns an 8-bit grayscale PNG with the same size as the input. Pixel value divided
by 255 is the change probability. If the two images have different sizes, the after image
is resized to the before image. Images smaller than 256 px are padded.

## Deploy

Vercel cannot run PyTorch, so the two parts are hosted separately.

- **Frontend on Vercel.** Import the GitHub repository, set **Root Directory** to
  `frontend`, add `VITE_API_URL` (the public URL of the backend, ending in `/predict`)
  and `VITE_DEFAULT_THRESHOLD`, then deploy. Environment variables are read at build
  time, so redeploy after changing them.
- **Backend on a Docker host,** for example a Hugging Face Space (Docker, CPU). The image
  needs `backend/`, `model/` and `checkpoints/siamese.pt`. The weights are about 81 MB,
  so use git LFS or a release asset, not a normal git commit. Set `ALLOWED_ORIGINS` to
  the Vercel address.

Free CPU hosting is slow: a full 1024 x 1024 pair is 49 tiles. Allow tens of seconds.

## Limitations

- The model is trained from scratch on LEVIR-CD+ only (637 training pairs). It works best
  on imagery like that dataset: sharp Google Earth images at about 0.5 m per pixel, with
  new buildings appearing on open ground.
- On other regions, other resolutions, or other kinds of change (for example old houses
  replaced by tall apartment blocks, long shadows), it can miss changes. This is a limit
  of the training data, not of the app.
- The example images on the landing page should be pairs from the test split. Do not use
  training pairs as examples, because they look better than the real performance.
- The threshold slider changes what counts as "changed". The validation set is the right
  place to choose a default.

## Credits

Dataset: [LEVIR-CD+](https://huggingface.co/datasets/blanchon/LEVIR_CDPlus).
The license of the dataset is listed as unknown, so the data is not included in this repository.
