"""FastAPI entrypoint for BrainZone LMS Recommendation Service (Port 8087)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Dict, List, Optional, Tuple

from fastapi import BackgroundTasks, FastAPI, Header, Query
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .db_repository import fetch_lms_training_data
from .event_consumer import LmsEventConsumer
from .ml_engine import HybridRecommenderEngine
from .schemas import (
    CourseRecord,
    InteractionRecord,
    RecommendationResponse,
    RecommendedCourseDTO,
    RetrainResponse,
    TelemetryEventRequest,
    TelemetryEventResponse,
)
from .seed_data import get_seed_courses, get_seed_interactions
from .store import TelemetryAndCacheStore

logger = logging.getLogger("recommendation.api")

engine = HybridRecommenderEngine()
store = TelemetryAndCacheStore()
_sync_lock = threading.Lock()
_sync_stop_event = threading.Event()
_sync_thread: Optional[threading.Thread] = None
_last_sync_ts: float = 0.0
_db_source_status: Dict[str, bool] = {
    "courseDb": False,
    "enrollmentDb": False,
    "communityDb": False,
    "authDb": False,
}


def _load_training_dataset() -> Tuple[List[CourseRecord], List[InteractionRecord], str]:
    """Load real data from PostgreSQL LMS DBs; fall back to seed data if DB is disabled or offline."""
    global _db_source_status
    if not config.DB_SYNC_ENABLED:
        return get_seed_courses(), get_seed_interactions(), "seed_disabled_db"

    try:
        courses, interactions, status_info = fetch_lms_training_data()
        _db_source_status = status_info
        published = [c for c in courses if c.status == "PUBLISHED"]
        if published:
            return courses, interactions, "postgresql"
        # Connected to live course_db, but catalog has 0 PUBLISHED courses yet
        logger.info("Connected to course_db with 0 PUBLISHED courses; waiting for catalog seed.")
        return courses, interactions, "postgresql_empty"
    except Exception as exc:
        logger.info("Live PostgreSQL sync unavailable (%s); falling back to seed dataset.", exc)
        if config.FALLBACK_TO_SEED_ON_DB_ERROR:
            return get_seed_courses(), get_seed_interactions(), "seed_fallback"
        raise


def sync_and_fit(version_tag: Optional[str] = None, reason: str = "startup") -> Tuple[dict, int, int, str]:
    """Synchronize datasets from LMS DBs, retrain Hybrid model, persist snapshots & warm cache."""
    global _last_sync_ts
    with _sync_lock:
        courses, interactions, data_source = _load_training_dataset()
        metrics = engine.fit(courses, interactions, version_tag=version_tag, data_source=data_source)
        _last_sync_ts = time.monotonic()

        if data_source == "postgresql":
            store.db_store.sync_snapshots(courses, interactions)
        if engine.artifact_path is not None:
            store.db_store.record_model_artifact(
                model_version=engine.model_version,
                storage_uri=str(engine.artifact_path),
                hyperparameters={
                    "tau": config.HYBRID_TAU,
                    "gamma": config.IMPLICIT_GAMMA,
                    "w1_progress": config.WEIGHT_PROGRESS,
                    "w2_completion": config.WEIGHT_COMPLETION,
                    "w3_rating": config.WEIGHT_RATING,
                    "svd_components": config.SVD_COMPONENTS,
                    "bayesian_min_reviews": config.BAYESIAN_MIN_REVIEWS,
                    "reason": reason,
                    "data_source": data_source,
                },
                offline_metrics=metrics,
                trained_at=engine.trained_at,
            )
        store.clear_all_cache()
        logger.info(
            "Model trained reason=%s source=%s version=%s published=%d interactions=%d",
            reason,
            data_source,
            engine.model_version,
            len(engine.courses),
            len(interactions),
        )
        return metrics, len(engine.courses), len(interactions), data_source


def _periodic_sync_worker() -> None:
    """Background daemon loop that periodically syncs LMS DBs without ever blocking HTTP requests."""
    while not _sync_stop_event.is_set():
        interval = 10 if engine.data_source == "postgresql_empty" else max(5, config.AUTO_SYNC_INTERVAL_SECONDS)
        if _sync_stop_event.wait(timeout=interval):
            break
        if not config.DB_SYNC_ENABLED or config.AUTO_SYNC_INTERVAL_SECONDS <= 0:
            continue
        if time.monotonic() - _last_sync_ts < interval:
            continue
        try:
            sync_and_fit(reason="periodic_refresh")
        except Exception as exc:
            logger.warning("Periodic DB refresh skipped: %s", exc)


def _start_periodic_sync_worker() -> None:
    global _sync_thread
    if not config.DB_SYNC_ENABLED or config.AUTO_SYNC_INTERVAL_SECONDS <= 0:
        return
    if _sync_thread is not None and _sync_thread.is_alive():
        return
    _sync_stop_event.clear()
    _sync_thread = threading.Thread(
        target=_periodic_sync_worker,
        name="recommendation-periodic-sync",
        daemon=True,
    )
    _sync_thread.start()


def _stop_periodic_sync_worker() -> None:
    _sync_stop_event.set()
    if _sync_thread is not None and _sync_thread.is_alive():
        _sync_thread.join(timeout=2)


def _handle_realtime_enrollment(student_id: str, course_id: str) -> None:
    engine.mark_realtime_enrollment(student_id, course_id)
    store.invalidate_user_cache(student_id)


def _handle_realtime_course_suspended(course_id: str) -> None:
    engine.mark_course_suspended(course_id)
    store.clear_all_cache()


event_consumer = LmsEventConsumer(
    on_enrollment_created=_handle_realtime_enrollment,
    on_course_suspended=_handle_realtime_course_suspended,
    on_sync_requested=lambda reason: sync_and_fit(reason=f"rabbitmq:{reason}"),
)


# Bootstrap initial model at import time so both uvicorn and TestClient work seamlessly
sync_and_fit(version_tag="hybrid-v1.0", reason="bootstrap")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    event_consumer.start()
    _start_periodic_sync_worker()
    try:
        yield
    finally:
        _stop_periodic_sync_worker()
        event_consumer.stop()
        store.db_store.close()


app = FastAPI(
    title="BrainZone LMS — Recommendation Service",
    description="Hybrid Course Recommender System (TF-IDF + Implicit ALS/Item-kNN) with PostgreSQL, Redis, RabbitMQ & Telemetry.",
    version="1.1.0",
    lifespan=lifespan,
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


@app.get("/health")
def health_check():
    return {
        "status": "UP",
        "service": "recommendation-service",
        "modelVersion": engine.model_version,
        "dataSource": engine.data_source,
        "publishedCourses": len(engine.courses),
        "dbConnected": store.db_store.connected,
        "sourceDatabases": _db_source_status,
        "redisConnected": store._redis is not None,
        "rabbitmqConnected": event_consumer.connected,
        "trainedAt": engine.trained_at.isoformat(),
    }


def _select_top_k_with_diversity(
    candidates: List[RecommendedCourseDTO],
    exclude_set: set,
    limit: int,
    max_per_category: int = 2,
) -> List[RecommendedCourseDTO]:
    eligible = [item for item in candidates if item.courseId not in exclude_set]
    if len(eligible) <= limit:
        return eligible[:limit]
    selected: List[RecommendedCourseDTO] = []
    overflow: List[RecommendedCourseDTO] = []
    cat_counts: Dict[str, int] = {}
    for item in eligible:
        if cat_counts.get(item.category, 0) < max_per_category:
            selected.append(item)
            cat_counts[item.category] = cat_counts.get(item.category, 0) + 1
            if len(selected) >= limit:
                break
        else:
            overflow.append(item)
    final_items = (selected + overflow)[:limit]

    # Preserve 1 Item Cold-Start exploration slot when slicing Top-20 cached candidates down to limit >= 4
    if (
        config.ENABLE_NEW_ITEM_EXPLORATION_SLOT
        and limit >= 4
        and final_items
        and not any(item.reason.startswith("Khóa học mới") for item in final_items)
    ):
        chosen_ids = {item.courseId for item in final_items}
        best_new = next(
            (item for item in eligible if item.courseId not in chosen_ids and item.reason.startswith("Khóa học mới")),
            None,
        )
        if best_new is not None:
            final_items[-1] = best_new

    return final_items


@app.get("/api/v1/recommendations/me", response_model=RecommendationResponse)
def get_personalized_recommendations(
    background_tasks: BackgroundTasks,
    limit: int = Query(default=4, ge=1, le=20),
    placement: str = Query(default="HOME"),
    exclude: Optional[str] = Query(default=None, description="Comma-separated course IDs to exclude"),
    interests: Optional[str] = Query(default=None, description="Onboarding interests for n_u=0 cold-start"),
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
):
    student_id = x_user_id.strip() if x_user_id and x_user_id.strip() else None
    exclude_set = store.get_dismissed(student_id)
    exclude_set |= engine.get_realtime_excluded_courses(student_id)
    if exclude:
        exclude_set |= {cid.strip() for cid in exclude.split(",") if cid.strip()}

    # Use Redis/in-memory Top-20 cache when not using ad-hoc onboarding query
    cache_key = None
    if not interests:
        user_key = student_id or "guest"
        cache_key = f"rec:user:{user_key}:topK"

    cached = store.cache_get(cache_key) if cache_key else None
    if cached and cached.get("modelVersion") == engine.model_version:
        cached_dtos = [RecommendedCourseDTO(**item) for item in cached.get("items", [])]
        items = _select_top_k_with_diversity(cached_dtos, exclude_set, limit)
        alpha = float(cached.get("alphaWeight", 0.0))
        strategy = str(cached.get("strategy", "HYBRID_ADAPTIVE"))
    else:
        candidate_items, alpha, strategy = engine.recommend_for_user(
            student_id=student_id,
            limit=max(20, limit),
            exclude_course_ids=set() if cache_key else exclude_set,
            onboarding_interests=interests,
        )
        if cache_key and candidate_items:
            store.cache_set(
                cache_key,
                {
                    "modelVersion": engine.model_version,
                    "alphaWeight": alpha,
                    "strategy": strategy,
                    "items": [i.model_dump() for i in candidate_items],
                },
            )
        items = _select_top_k_with_diversity(candidate_items, exclude_set, limit)

    impression_id = store.new_impression_id()
    background_tasks.add_task(
        store.record_impression,
        student_id=student_id,
        placement=placement,
        recommended_ids=[i.courseId for i in items],
        model_version=engine.model_version,
        impression_id=impression_id,
    )
    return RecommendationResponse(
        impressionId=impression_id,
        modelVersion=engine.model_version,
        strategy=strategy,
        alphaWeight=alpha,
        placement=placement,
        dataSource=engine.data_source,
        generatedAt=datetime.now(timezone.utc),
        items=items,
    )


@app.get("/api/v1/recommendations/courses/{course_id}/related", response_model=RecommendationResponse)
def get_related_courses(
    course_id: str,
    background_tasks: BackgroundTasks,
    limit: int = Query(default=4, ge=1, le=12),
    exclude: Optional[str] = Query(default=None, description="Comma-separated course IDs to exclude"),
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
):
    student_id = x_user_id.strip() if x_user_id and x_user_id.strip() else None
    exclude_set = store.get_dismissed(student_id)
    exclude_set |= engine.get_realtime_excluded_courses(student_id)
    exclude_set.add(course_id)
    if exclude:
        exclude_set |= {cid.strip() for cid in exclude.split(",") if cid.strip()}

    cache_key = f"rec:course:{course_id}:related"
    cached = store.cache_get(cache_key)
    if cached and cached.get("modelVersion") == engine.model_version:
        cached_dtos = [RecommendedCourseDTO(**item) for item in cached.get("items", [])]
        items = [item for item in cached_dtos if item.courseId not in exclude_set][:limit]
        strategy = str(cached.get("strategy", "ITEM_HYBRID_SIMILARITY"))
    else:
        candidate_items, strategy = engine.recommend_related_courses(
            course_id=course_id,
            limit=max(12, limit),
            exclude_course_ids={course_id},
        )
        if candidate_items:
            store.cache_set(
                cache_key,
                {
                    "modelVersion": engine.model_version,
                    "strategy": strategy,
                    "items": [i.model_dump() for i in candidate_items],
                },
            )
        items = [item for item in candidate_items if item.courseId not in exclude_set][:limit]

    impression_id = store.new_impression_id()
    background_tasks.add_task(
        store.record_impression,
        student_id=student_id,
        placement="COURSE_DETAIL",
        recommended_ids=[i.courseId for i in items],
        model_version=engine.model_version,
        source_course_id=course_id,
        impression_id=impression_id,
    )
    return RecommendationResponse(
        impressionId=impression_id,
        modelVersion=engine.model_version,
        strategy=strategy,
        alphaWeight=0.35,
        placement="COURSE_DETAIL",
        dataSource=engine.data_source,
        generatedAt=datetime.now(timezone.utc),
        items=items,
    )


@app.post("/api/v1/recommendations/telemetry", response_model=TelemetryEventResponse)
def log_telemetry(
    payload: TelemetryEventRequest,
    background_tasks: BackgroundTasks,
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
):
    if not payload.studentId and x_user_id:
        payload.studentId = x_user_id.strip()
    event_id, recorded_at = store.prepare_telemetry(payload)
    background_tasks.add_task(store.persist_telemetry, event_id, payload, recorded_at)
    if payload.actionType == "ENROLL_ATTRIBUTED" and payload.studentId:
        engine.mark_realtime_enrollment(payload.studentId, payload.courseId)
        store.invalidate_user_cache(payload.studentId)
    return TelemetryEventResponse(
        status="RECORDED",
        eventId=event_id,
        recordedAt=recorded_at,
    )


@app.post("/api/v1/recommendations/retrain", response_model=RetrainResponse)
@app.post("/api/v1/recommendations/sync", response_model=RetrainResponse)
def trigger_retrain():
    metrics, course_count, inter_count, data_source = sync_and_fit(reason="manual_retrain")
    return RetrainResponse(
        status="COMPLETED",
        modelVersion=engine.model_version,
        dataSource=data_source,
        artifactPath=str(engine.artifact_path) if engine.artifact_path else "",
        courseCount=course_count,
        interactionCount=inter_count,
        offlineMetrics=metrics,
        trainedAt=engine.trained_at,
    )


@app.get("/api/v1/recommendations/metrics")
def get_service_metrics():
    return {
        "modelVersion": engine.model_version,
        "dataSource": engine.data_source,
        "trainedAt": engine.trained_at.isoformat(),
        "artifactPath": str(engine.artifact_path) if engine.artifact_path else None,
        "offlineMetrics": engine.offline_metrics,
        "sourceDatabases": _db_source_status,
        "rabbitmqConnected": event_consumer.connected,
        "telemetry": store.stats(),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=config.SERVICE_HOST, port=config.SERVICE_PORT, reload=False)
