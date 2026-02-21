"""Application configuration."""
import os
from pathlib import Path

# Project root (parent of backend/) so landscape_ranker can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Device for ML: "cuda" or "cpu"
DEVICE = os.getenv("DEVICE", "cpu")

# Temp directory for uploaded images (created per request, then deleted)
UPLOAD_TEMP_DIR_NAME = "rank_uploads"

# CORS
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")

# Max file size per image (MB)
MAX_IMAGE_SIZE_MB = int(os.getenv("MAX_IMAGE_SIZE_MB", "20"))

# Required number of images
REQUIRED_IMAGE_COUNT = 10
