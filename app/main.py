"""FastAPI entrypoint for BrainZone LMS Recommendation Service (Port 8087)."""

from datetime import datetime, timezone
from typing import Optional
from fastapi import FastAPI, Header, Query
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .ml_engine import HybridRecommenderEngine
from .schemas import (
    RecommendationResponse,
    RetrainResponse,
    TelemetryEventRequest,
    TelemetryEventResponse,
)
from .seed_data import get_seed_courses, get_seed_interactions
from .store import TelemetryAndCacheStore

app = FastAPI(
    title="BrainZone LMS — Recommendation Service",
    description="Hybrid Course Recommender System (TF-IDF + Implicit SVD/Item-kNN) with Telemetry & Cold-Start.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://localhost:8080",
        "http://localhost",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = HybridRecommenderEngine()
store = TelemetryAndCacheStore()

# Bootstrap initial Hybrid model on startup
engine.fit(get_seed_courses(), get_seed_interactions(), version_tag="hybrid-v1.0")


@app.get("/health")
def health_check():
    return {
        "status": "UP",
        "service": "recommendation-service",
        "modelVersion": engine.model_version,
        "publishedCourses": len(engine.courses),
        "trainedAt": engine.trained_at.isoformat(),
    }


@app.get("/api/v1/recommendations/me", response_model=RecommendationResponse)
def get_personalized_recommendations(
    limit: int = Query(default=4, ge=1, le=20),
    placement: str = Query(default="HOME"),
    exclude: Optional[str] = Query(default=None, description="Comma-separated course IDs to exclude"),
    interests: Optional[str] = Query(default=None, description="Onboarding interests for n_u=0 cold-start"),
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
):
    student_id = x_user_id.strip() if x_user_id and x_user_id.strip() else None
    exclude_set = store.get_dismissed(student_id)
    if exclude:
        exclude_set |= {cid.strip() for cid in exclude.split(",") if cid.strip()}

    items, alpha, strategy = engine.recommend_for_user(
        student_id=student_id,
        limit=limit,
        exclude_course_ids=exclude_set,
        onboarding_interests=interests,
    )
    impression_id = store.record_impression(
        student_id=student_id,
        placement=placement,
        recommended_ids=[i.courseId for i in items],
        model_version=engine.model_version,
    )
    return RecommendationResponse(
        impressionId=impression_id,
        modelVersion=engine.model_version,
        strategy=strategy,
        alphaWeight=alpha,
        placement=placement,
        generatedAt=datetime.now(timezone.utc),
        items=items,
    )


@app.get("/api/v1/recommendations/courses/{course_id}/related", response_model=RecommendationResponse)
def get_related_courses(
    course_id: str,
    limit: int = Query(default=4, ge=1, le=12),
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
):
    student_id = x_user_id.strip() if x_user_id and x_user_id.strip() else None
    exclude_set = store.get_dismissed(student_id)
    items, strategy = engine.recommend_related_courses(
        course_id=course_id,
        limit=limit,
        exclude_course_ids=exclude_set,
    )
    impression_id = store.record_impression(
        student_id=student_id,
        placement="COURSE_DETAIL",
        recommended_ids=[i.courseId for i in items],
        model_version=engine.model_version,
        source_course_id=course_id,
    )
    return RecommendationResponse(
        impressionId=impression_id,
        modelVersion=engine.model_version,
        strategy=strategy,
        alphaWeight=0.35,
        placement="COURSE_DETAIL",
        generatedAt=datetime.now(timezone.utc),
        items=items,
    )


@app.post("/api/v1/recommendations/telemetry", response_model=TelemetryEventResponse)
def log_telemetry(
    payload: TelemetryEventRequest,
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
):
    if not payload.studentId and x_user_id:
        payload.studentId = x_user_id.strip()
    event_id, recorded_at = store.record_telemetry(payload)
    return TelemetryEventResponse(
        status="RECORDED",
        eventId=event_id,
        recordedAt=recorded_at,
    )


@app.post("/api/v1/recommendations/retrain", response_model=RetrainResponse)
def trigger_retrain():
    courses = get_seed_courses()
    interactions = get_seed_interactions()
    metrics = engine.fit(courses, interactions)
    store.clear_all_cache()
    return RetrainResponse(
        status="COMPLETED",
        modelVersion=engine.model_version,
        artifactPath=str(engine.artifact_path),
        courseCount=len(engine.courses),
        interactionCount=len(interactions),
        offlineMetrics=metrics,
        trainedAt=engine.trained_at,
    )


@app.get("/api/v1/recommendations/metrics")
def get_service_metrics():
    return {
        "modelVersion": engine.model_version,
        "trainedAt": engine.trained_at.isoformat(),
        "artifactPath": str(engine.artifact_path),
        "offlineMetrics": engine.offline_metrics,
        "telemetry": store.stats(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=config.SERVICE_HOST, port=config.SERVICE_PORT, reload=False)
