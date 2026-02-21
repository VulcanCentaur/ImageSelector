"""
FastAPI application for Landscape Aesthetic Ranker.
Serves the React frontend and exposes /api/rank for image ranking.
"""
import sys
from pathlib import Path

# Ensure project root is on path so landscape_ranker can be imported
_backend_dir = Path(__file__).resolve().parent.parent
_project_root = _backend_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import CORS_ORIGINS
from app.routes import rank

app = FastAPI(
    title="Landscape Aesthetic Ranker API",
    description="NIMA + CLIP landscape image ranking — upload 10 images, get the best one.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(rank.router, prefix="/api", tags=["rank"])


@app.get("/health")
def health():
    return {"status": "ok"}
