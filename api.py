"""
FastAPI wrapper for Landscape Aesthetic Ranker
Production-ready API endpoint
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from typing import List
import shutil
import os
from pathlib import Path
import tempfile

from landscape_ranker import LandscapeAestheticRanker

app = FastAPI(title="Landscape Aesthetic Ranker API")

# Initialize ranker once at startup
ranker = None

@app.on_event("startup")
async def startup_event():
    global ranker
    # Use CPU for serverless/cloud deployments, GPU if available
    device = 'cuda' if os.environ.get('USE_GPU', 'false').lower() == 'true' else 'cpu'
    ranker = LandscapeAestheticRanker(device=device)
    print(f"✅ Landscape Ranker initialized on {device}")


@app.post("/rank")
async def rank_images(files: List[UploadFile] = File(...)):
    """
    Upload 2-10 landscape images and get them ranked
    
    Returns JSON with:
    - best_image: The top-ranked image filename
    - rankings: All images sorted by score
    - scores: Detailed scores for each image
    """
    if len(files) < 2:
        raise HTTPException(status_code=400, detail="Please upload at least 2 images")
    
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 images allowed")
    
    # Create temporary directory for uploaded files
    temp_dir = tempfile.mkdtemp()
    image_paths = []
    
    try:
        # Save uploaded files
        for file in files:
            file_path = os.path.join(temp_dir, file.filename)
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            image_paths.append(file_path)
        
        # Rank images
        ranked_results = ranker.rank_images(image_paths)
        
        if not ranked_results:
            raise HTTPException(status_code=500, detail="Could not process any images")
        
        # Format response
        best_image = Path(ranked_results[0][0]).name
        
        rankings = []
        for rank, (img_path, scores) in enumerate(ranked_results, 1):
            rankings.append({
                "rank": rank,
                "filename": Path(img_path).name,
                "final_score": round(scores['final_score'], 2),
                "nima_aesthetic": round(scores['nima_score'], 2),
                "clip_semantic": round(scores['clip_score'], 2),
                "sharpness": round(scores['sharpness'], 0),
                "exposure": round(scores['exposure'], 2),
                "vibrancy": round(scores['vibrancy'], 2),
                "horizon_alignment": round(scores['horizon_alignment'], 2)
            })
        
        return JSONResponse({
            "best_image": best_image,
            "total_images": len(rankings),
            "rankings": rankings
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing images: {str(e)}")
    
    finally:
        # Cleanup temporary files
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/best")
async def get_best_image(files: List[UploadFile] = File(...)):
    """
    Upload 2-10 landscape images and get only the best one
    
    Returns JSON with just the best image and its score
    """
    if len(files) < 2:
        raise HTTPException(status_code=400, detail="Please upload at least 2 images")
    
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 images allowed")
    
    temp_dir = tempfile.mkdtemp()
    image_paths = []
    
    try:
        # Save uploaded files
        for file in files:
            file_path = os.path.join(temp_dir, file.filename)
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            image_paths.append(file_path)
        
        # Get best image
        best_img_path, scores = ranker.get_best_image(image_paths)
        
        return JSONResponse({
            "best_image": Path(best_img_path).name,
            "score": round(scores['final_score'], 2),
            "details": {
                "nima_aesthetic": round(scores['nima_score'], 2),
                "clip_semantic": round(scores['clip_score'], 2),
                "sharpness": round(scores['sharpness'], 0),
                "exposure": round(scores['exposure'], 2),
                "vibrancy": round(scores['vibrancy'], 2),
                "horizon_alignment": round(scores['horizon_alignment'], 2)
            }
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing images: {str(e)}")
    
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "model": "NIMA + CLIP"}


@app.get("/")
async def root():
    """API information"""
    return {
        "name": "Landscape Aesthetic Ranker API",
        "version": "1.0.0",
        "endpoints": {
            "/rank": "POST - Upload 2-10 images, get full rankings",
            "/best": "POST - Upload 2-10 images, get only the best one",
            "/health": "GET - Health check"
        },
        "description": "AI-powered landscape image ranking using NIMA + CLIP"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
