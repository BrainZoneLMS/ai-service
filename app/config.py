"""Configuration settings for BrainZone LMS Recommendation Service."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(BASE_DIR / "artifacts")))
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

SERVICE_HOST = os.getenv("RECOMMENDATION_HOST", "0.0.0.0")
SERVICE_PORT = int(os.getenv("RECOMMENDATION_PORT", "8087"))

# Optional Redis cache (falls back gracefully to in-memory cache if unavailable)
REDIS_URL = os.getenv("REDIS_URL", "")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "86400"))

# Hybrid Recommender hyperparameters (matching report Eq. 2.10, 3.2, 3.3)
HYBRID_TAU = float(os.getenv("HYBRID_TAU", "3.0"))
IMPLICIT_GAMMA = float(os.getenv("IMPLICIT_GAMMA", "10.0"))
WEIGHT_PROGRESS = float(os.getenv("WEIGHT_PROGRESS", "1.5"))
WEIGHT_COMPLETION = float(os.getenv("WEIGHT_COMPLETION", "2.0"))
WEIGHT_RATING = float(os.getenv("WEIGHT_RATING", "1.5"))
SVD_COMPONENTS = int(os.getenv("SVD_COMPONENTS", "6"))
BAYESIAN_MIN_REVIEWS = float(os.getenv("BAYESIAN_MIN_REVIEWS", "20.0"))
MIN_WATCHED_SECONDS_TRUST = int(os.getenv("MIN_WATCHED_SECONDS_TRUST", "120"))
