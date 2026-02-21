"""
POST /api/rank: accept 10 images, return best image (base64) and scores.
"""
import base64
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import REQUIRED_IMAGE_COUNT
from app.services.ranker_service import rank_uploaded_images

router = APIRouter()


@router.post("/rank")
async def rank_images(
    images: list[UploadFile] = File(..., description=f"Exactly {REQUIRED_IMAGE_COUNT} landscape images"),
):
    if len(images) != REQUIRED_IMAGE_COUNT:
        raise HTTPException(
            status_code=400,
            detail=f"Exactly {REQUIRED_IMAGE_COUNT} images are required. Received {len(images)}.",
        )

    try:
        best_bytes, best_filename, best_scores, ranking_list = await rank_uploaded_images(images)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ranking failed: {str(e)}")

    best_b64 = base64.b64encode(best_bytes).decode("ascii")
    # Infer media type from filename for data URL
    ext = (best_filename or "").lower().split(".")[-1]
    media_type = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png" if ext == "png" else "image/webp"

    return {
        "best_image_base64": best_b64,
        "best_image_media_type": media_type,
        "best_filename": best_filename,
        "scores": {
            "final_score": round(best_scores["final_score"], 2),
            "nima_score": round(best_scores["nima_score"], 2),
            "clip_score": round(best_scores["clip_score"], 2),
            "sharpness_normalized": round(best_scores["sharpness_normalized"], 2),
            "exposure": round(best_scores["exposure"], 2),
            "vibrancy": round(best_scores["vibrancy"], 2),
            "horizon_alignment": round(best_scores["horizon_alignment"], 2),
        },
        "ranking": ranking_list,
    }
