"""Configuration settings for BrainZone LMS Recommendation Service."""

import os
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _build_pg_dsn(prefix: str, default_host: str, default_port: int, default_db: str, default_user: str, default_pass: str) -> str:
    explicit = os.getenv(f"{prefix}_DSN", "").strip()
    if explicit:
        return explicit
    host = os.getenv(f"{prefix}_HOST", default_host).strip()
    port = os.getenv(f"{prefix}_PORT", str(default_port)).strip()
    dbname = os.getenv(f"{prefix}_NAME", default_db).strip()
    user = os.getenv(f"{prefix}_USER", default_user).strip()
    password = os.getenv(f"{prefix}_PASSWORD", default_pass).strip()
    return f"postgresql://{user}:{password}@{host}:{port}/{dbname}"


BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(BASE_DIR / "artifacts")))
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

SERVICE_HOST = os.getenv("RECOMMENDATION_HOST", "0.0.0.0")
SERVICE_PORT = int(os.getenv("RECOMMENDATION_PORT", "8087"))

# Database integration settings (PostgreSQL 16 per BrainZone LMS Database-per-Service)
DB_SYNC_ENABLED = _env_bool("DB_SYNC_ENABLED", True)
FALLBACK_TO_SEED_ON_DB_ERROR = _env_bool("FALLBACK_TO_SEED_ON_DB_ERROR", True)
DB_CONNECT_TIMEOUT = int(os.getenv("DB_CONNECT_TIMEOUT", "2"))
DB_POOL_MIN_CONN = int(os.getenv("DB_POOL_MIN_CONN", "1"))
DB_POOL_MAX_CONN = int(os.getenv("DB_POOL_MAX_CONN", "10"))
AUTO_SYNC_INTERVAL_SECONDS = int(os.getenv("AUTO_SYNC_INTERVAL_SECONDS", "60"))

# Default fallback uses 127.0.0.1 to avoid Windows IPv6 (::1) -> IPv4 2s connect delay;
# in Docker/Kubernetes production, override via *_HOST or *_DSN environment variables.
COURSE_DB_DSN = _build_pg_dsn("COURSE_DB", "127.0.0.1", 5433, "course_db", "course_user", "course_secure_pass_2026")
COMMUNITY_DB_DSN = _build_pg_dsn("COMMUNITY_DB", "127.0.0.1", 5434, "community_db", "comm_user", "comm_secure_pass_2026")
ENROLLMENT_DB_DSN = _build_pg_dsn("ENROLLMENT_DB", "127.0.0.1", 5435, "enrollment_db", "enroll_user", "enroll_secure_pass_2026")
AUTH_DB_DSN = _build_pg_dsn("AUTH_DB", "127.0.0.1", 5432, "auth_db", "auth_user", "auth_secure_pass_2026")
RECOMMENDATION_DB_DSN = _build_pg_dsn(
    "RECOMMENDATION_DB", "127.0.0.1", 5438, "recommendation_db", "rec_user", "rec_secure_pass_2026"
)

# Public MinIO URL to rewrite internal docker hostnames (http://minio:9000 -> http://localhost:9000)
MINIO_PUBLIC_URL = os.getenv("MINIO_PUBLIC_URL", "http://localhost:9000").rstrip("/")

# Redis cache (falls back gracefully to in-memory cache if unavailable)
REDIS_URL = os.getenv("REDIS_URL", "redis://:redis_secure_pass_2026@127.0.0.1:6379/0")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "86400"))
DISMISSED_CACHE_TTL_SECONDS = int(os.getenv("DISMISSED_CACHE_TTL_SECONDS", "300"))

# RabbitMQ event bus (falls back gracefully if unavailable)
RABBITMQ_ENABLED = _env_bool("RABBITMQ_ENABLED", True)
RABBITMQ_URL = os.getenv("RABBITMQ_URL", "amqp://lms_rabbit_admin:lms_rabbit_secure_pass_2026@127.0.0.1:5672/%2F")
RABBITMQ_EXCHANGE = os.getenv("RABBITMQ_EXCHANGE", "lms.events")
RABBITMQ_QUEUE = os.getenv("RABBITMQ_QUEUE", "recommendation.sync.queue")

# Hybrid Recommender hyperparameters (empirically tuned on 66,093 real MOOC interactions;
# matching report Eq. 2.10, 3.2, 3.3, 3.4 & Table 5.7)
HYBRID_TAU = float(os.getenv("HYBRID_TAU", "1.0"))
IMPLICIT_GAMMA = float(os.getenv("IMPLICIT_GAMMA", "10.0"))
WEIGHT_PROGRESS = float(os.getenv("WEIGHT_PROGRESS", "1.5"))
WEIGHT_COMPLETION = float(os.getenv("WEIGHT_COMPLETION", "2.0"))
WEIGHT_RATING = float(os.getenv("WEIGHT_RATING", "1.5"))
SVD_COMPONENTS = int(os.getenv("SVD_COMPONENTS", "16"))
BAYESIAN_MIN_REVIEWS = float(os.getenv("BAYESIAN_MIN_REVIEWS", "20.0"))
MIN_WATCHED_SECONDS_TRUST = int(os.getenv("MIN_WATCHED_SECONDS_TRUST", "120"))
READING_COMPLETED_SECONDS_EQUIV = int(os.getenv("READING_COMPLETED_SECONDS_EQUIV", "180"))
ENABLE_NEW_ITEM_EXPLORATION_SLOT = _env_bool("ENABLE_NEW_ITEM_EXPLORATION_SLOT", True)
ITEM_COLD_START_MIN_CB_SCORE = float(os.getenv("ITEM_COLD_START_MIN_CB_SCORE", "0.45"))
