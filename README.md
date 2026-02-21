# Landscape Aesthetic Ranker

NIMA + CLIP + technical metrics for ranking landscape images. This repo includes the ML logic and a full-stack app: **Python (FastAPI) backend** and **React (Vite) frontend**.

## Structure

- **`landscape_ranker.py`** — Core ML (NIMA, CLIP, sharpness, exposure, etc.). Unchanged algorithms.
- **`backend/`** — FastAPI app: upload 10 images, run ranker, return best image + scores.
- **`frontend/`** — React + TypeScript (Vite): upload UI, call API, show best image and ranking.

No database; stateless. Ready to add DB later if needed.

## Backend (Python)

Use the existing venv (torch, clip, etc. are in project root). Run the API from the **backend** directory so the `app` package resolves; the app adds the project root to `sys.path` so `landscape_ranker` is imported from the repo root.

```bash
# From project root
source venv/bin/activate
pip install -r backend/requirements.txt   # if needed

# Run API from backend dir (http://localhost:8000)
cd backend && uvicorn app.main:app --reload --host 0.0.0.0
```

- **Health:** `GET /health`
- **Rank:** `POST /api/rank` with form field `images` (10 files). Returns best image (base64), scores, and full ranking.

Optional env (see `backend/.env.example`): `DEVICE=cuda`, `CORS_ORIGINS=...`.

## Frontend (React)

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server proxies `/api` and `/health` to the backend (default http://localhost:8000). Upload 10 images, click “Rank images”, then see the best image and scores.

- **Build:** `npm run build`
- **Preview:** `npm run preview`

## Flow

1. User selects 10 images in the browser.
2. Frontend sends them to `POST /api/rank`.
3. Backend saves to a temp dir, runs `LandscapeAestheticRanker` (no algorithm changes), returns best image (base64) + scores + ranking.
4. Frontend shows the best image and score breakdown.
