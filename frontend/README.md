# ChangeScope – React + Vite

```bash
npm install
npm run dev        # local dev server
npm run build      # production build -> dist/
```

Deploy on Vercel: import the folder (framework: Vite, build `npm run build`, output `dist`).

## Connecting the real model
Set `VITE_API_URL` (Vercel → Settings → Environment Variables, or a local `.env`), e.g.
`VITE_API_URL=https://your-api.example.com/predict`.

API contract: `POST multipart/form-data` with files `before` and `after`;
respond with a grayscale PNG (same size as the input) whose brightness is the change probability
(sigmoid output × 255). The threshold slider is applied in the browser.
When `VITE_API_URL` is empty the app uses an in-browser MOCK predictor.
