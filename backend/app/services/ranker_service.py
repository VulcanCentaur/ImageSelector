"""
Service that accepts uploaded image files, runs the landscape ranker (no algorithm changes),
and returns the best image and scores. Uses temp directory; cleans up after.
"""
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import List, Tuple

from fastapi import UploadFile

from app.config import DEVICE, PROJECT_ROOT, REQUIRED_IMAGE_COUNT

# Import the existing ranker (algorithm unchanged)
from landscape_ranker import LandscapeAestheticRanker


ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}


def _ensure_project_root_on_path():
    """Ensure PROJECT_ROOT is on sys.path for landscape_ranker import."""
    import sys
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _save_upload(upload: UploadFile, dest_dir: Path) -> Path:
    """Save one uploaded file to dest_dir with a unique name; return path."""
    ext = Path(upload.filename or "img").suffix or ".jpg"
    if ext.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
        ext = ".jpg"
    path = dest_dir / f"{uuid.uuid4().hex}{ext}"
    with path.open("wb") as f:
        content = upload.file.read()
        f.write(content)
    return path


async def rank_uploaded_images(
    files: List[UploadFile],
) -> Tuple[bytes, str, dict, list]:
    """
    Save uploads to a temp dir, run the ranker, return best image bytes, filename, scores, and full ranking.
    Does not modify any algorithm code.

    Returns:
        (best_image_bytes, best_filename, best_scores_dict, ranking_list)
    """
    if len(files) != REQUIRED_IMAGE_COUNT:
        raise ValueError(f"Exactly {REQUIRED_IMAGE_COUNT} images required, got {len(files)}")

    for f in files:
        if f.content_type and f.content_type.lower() not in ALLOWED_CONTENT_TYPES:
            raise ValueError(f"Invalid content type: {f.content_type}. Allowed: {ALLOWED_CONTENT_TYPES}")

    _ensure_project_root_on_path()
    ranker = LandscapeAestheticRanker(device=DEVICE)

    temp_dir = Path(tempfile.mkdtemp(prefix="rank_"))
    try:
        image_paths: List[Path] = []
        for upload in files:
            path = _save_upload(upload, temp_dir)
            image_paths.append(path)

        path_strs = [str(p) for p in image_paths]
        ranked = ranker.rank_images(path_strs)
        if not ranked:
            raise ValueError("No images could be processed by the ranker.")

        best_path, best_scores = ranked[0]
        best_path = Path(best_path)
        best_bytes = best_path.read_bytes()

        # Build ranking list for frontend (filename -> score info)
        filenames = [Path(p).name for p in path_strs]
        path_to_orig_index = {str(p): i for i, p in enumerate(image_paths)}
        ranking_list = []
        for path_str, scores in ranked:
            idx = path_to_orig_index.get(path_str, 0)
            orig_name = files[idx].filename or path_str
            ranking_list.append({
                "filename": orig_name,
                "final_score": round(scores["final_score"], 2),
                "nima_score": round(scores["nima_score"], 2),
                "clip_score": round(scores["clip_score"], 2),
                "sharpness_normalized": round(scores["sharpness_normalized"], 2),
                "exposure": round(scores["exposure"], 2),
                "vibrancy": round(scores["vibrancy"], 2),
                "horizon_alignment": round(scores["horizon_alignment"], 2),
            })

        best_path_str = str(best_path)
        idx = path_to_orig_index.get(best_path_str, 0)
        best_filename = files[idx].filename or best_path.name
        return best_bytes, best_filename, best_scores, ranking_list
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
