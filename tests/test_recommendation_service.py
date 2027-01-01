"""Unit & API integration tests for BrainZone LMS Recommendation Service."""

import json
import os
from pathlib import Path

# Keep unit tests deterministic regardless of whether local Docker containers are running
os.environ["DB_SYNC_ENABLED"] = "false"
os.environ["RABBITMQ_ENABLED"] = "false"
os.environ["REDIS_URL"] = ""

from fastapi.testclient import TestClient  # noqa: E402
from app.db_repository import RecommendationDbStore, fetch_lms_training_data  # noqa: E402
from app.event_consumer import LmsEventConsumer  # noqa: E402
from app.main import app, engine, store  # noqa: E402
from app.ml_engine import HybridRecommenderEngine  # noqa: E402
from app.schemas import CourseRecord, InteractionRecord, TelemetryEventRequest  # noqa: E402
from app.seed_data import get_seed_courses, get_seed_interactions  # noqa: E402

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "UP"
    assert body["service"] == "recommendation-service"
    assert body["publishedCourses"] >= 8
    assert "dataSource" in body
    # Ensure SUSPENDED course is strictly excluded from published model
    assert "rec-suspended-demo" not in engine.course_idx


def test_cold_start_guest_recommendations():
    res = client.get("/api/v1/recommendations/me?limit=4&placement=HOME")
    assert res.status_code == 200
    body = res.json()
    assert body["strategy"] == "COLD_START_BAYESIAN_POPULAR"
    assert body["alphaWeight"] == 0.0
    assert len(body["items"]) == 4
    assert all(item["courseId"] != "rec-suspended-demo" for item in body["items"])


def test_personalized_hybrid_recommendations_exclude_enrolled():
    res = client.get(
        "/api/v1/recommendations/me?limit=4&placement=DASHBOARD",
        headers={"X-User-Id": "stu-001"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["strategy"] == "HYBRID_ADAPTIVE"
    assert body["alphaWeight"] == 0.75  # n_u = 3, tau = 1.0 -> 3/(3+1) = 0.75
    returned_ids = {item["courseId"] for item in body["items"]}
    # stu-001 already enrolled in java, spring-boot, postgresql
    assert "rec-java-core-oop" not in returned_ids
    assert "rec-spring-boot-microservices" not in returned_ids
    assert "rec-postgresql-tuning" not in returned_ids


def test_related_courses_endpoint():
    res = client.get("/api/v1/recommendations/courses/rec-java-core-oop/related?limit=3")
    assert res.status_code == 200
    body = res.json()
    assert body["strategy"] == "ITEM_HYBRID_SIMILARITY"
    assert len(body["items"]) == 3
    ids = [i["courseId"] for i in body["items"]]
    assert "rec-java-core-oop" not in ids
    assert "rec-spring-boot-microservices" in ids


def test_telemetry_dismiss_filters_future_recommendations():
    res1 = client.get(
        "/api/v1/recommendations/me?limit=4&placement=DASHBOARD",
        headers={"X-User-Id": "stu-telemetry-test"},
    )
    assert res1.status_code == 200
    body1 = res1.json()
    first_course = body1["items"][0]["courseId"]

    tel_res = client.post(
        "/api/v1/recommendations/telemetry",
        headers={"X-User-Id": "stu-telemetry-test"},
        json={
            "impressionId": body1["impressionId"],
            "courseId": first_course,
            "rankPosition": 1,
            "actionType": "DISMISS",
            "placement": "DASHBOARD",
        },
    )
    assert tel_res.status_code == 200
    assert tel_res.json()["status"] == "RECORDED"

    res2 = client.get(
        "/api/v1/recommendations/me?limit=4&placement=DASHBOARD",
        headers={"X-User-Id": "stu-telemetry-test"},
    )
    assert res2.status_code == 200
    ids2 = {i["courseId"] for i in res2.json()["items"]}
    assert first_course not in ids2


def test_enroll_attributed_telemetry_excludes_course_immediately():
    user_id = "stu-enroll-attr-test"
    res1 = client.get(
        "/api/v1/recommendations/me?limit=4&placement=COURSES",
        headers={"X-User-Id": user_id},
    )
    assert res1.status_code == 200
    first_course = res1.json()["items"][0]["courseId"]

    tel_res = client.post(
        "/api/v1/recommendations/telemetry",
        headers={"X-User-Id": user_id},
        json={
            "impressionId": res1.json()["impressionId"],
            "courseId": first_course,
            "rankPosition": 1,
            "actionType": "ENROLL_ATTRIBUTED",
            "placement": "COURSES",
        },
    )
    assert tel_res.status_code == 200

    res2 = client.get(
        "/api/v1/recommendations/me?limit=4&placement=COURSES",
        headers={"X-User-Id": user_id},
    )
    assert res2.status_code == 200
    assert first_course not in {i["courseId"] for i in res2.json()["items"]}


def test_anti_poisoning_filters_zero_watch_bot():
    assert "bot-fake-01" not in engine.user_idx


def test_retrain_and_metrics_endpoint():
    res = client.post("/api/v1/recommendations/retrain")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "COMPLETED"
    artifact = Path(body["artifactPath"])
    assert artifact.exists()
    try:
        metrics = body["offlineMetrics"]
        for key in ("precision_at_k", "recall_at_k", "ndcg_at_k", "catalog_coverage"):
            assert key in metrics
            assert 0.0 <= metrics[key] <= 1.0

        m_res = client.get("/api/v1/recommendations/metrics")
        assert m_res.status_code == 200
        assert "telemetry" in m_res.json()
    finally:
        if artifact.name != "hybrid-v1.0.joblib" and artifact.exists():
            artifact.unlink()


def test_onboarding_cold_start_and_item_cold_start():
    res = client.get("/api/v1/recommendations/me?limit=3&interests=python%20scikit-learn%20tfidf")
    assert res.status_code == 200
    body = res.json()
    assert body["strategy"] == "COLD_START_ONBOARDING_CB"
    assert body["alphaWeight"] == 0.0
    assert body["items"][0]["courseId"] == "rec-python-scikit"

    eng = HybridRecommenderEngine()
    courses = get_seed_courses() + [
        CourseRecord(
            course_id="rec-brand-new-java",
            title="Java 21 Concurrency & Loom Chuyên sâu",
            category="Backend Engineering",
            level="ADVANCED",
            skills_gained=["Java 21", "Virtual Threads", "Spring Boot 4"],
            status="PUBLISHED",
        )
    ]
    inters = get_seed_interactions() + [
        InteractionRecord(
            student_id="stu-disliked",
            course_id="rec-java-core-oop",
            progress_percent=50,
            watched_seconds=1000,
            rating=2,
        )
    ]
    eng.fit(courses, inters)
    if eng.artifact_path and eng.artifact_path.name != "hybrid-v1.0.joblib" and eng.artifact_path.exists():
        eng.artifact_path.unlink()
    assert eng.user_deep_counts.get("stu-disliked", 0) == 0
    assert eng.course_idx["rec-brand-new-java"] not in eng.items_in_cf
    items, _alpha, strategy = eng.recommend_for_user("stu-001", limit=5)
    assert strategy == "HYBRID_ADAPTIVE"
    assert any(i.courseId == "rec-brand-new-java" for i in items)


def test_fetch_lms_training_data_from_mock_postgres():
    """Verify live PostgreSQL row mapping across course_db, auth_db, enrollment_db & community_db."""
    c1 = "11111111-1111-1111-1111-111111111111"
    c2 = "22222222-2222-2222-2222-222222222222"
    c3 = "33333333-3333-3333-3333-333333333333"
    inst1 = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    stu_verified = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    stu_unverified = "cccccccc-cccc-cccc-cccc-cccccccccccc"

    class FakeCursor:
        def __init__(self, dsn: str):
            self.dsn = dsn
            self._rows = []
            self.description = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, query: str, params=()):
            q = " ".join(query.split()).lower()
            if "from courses c" in q:
                self._rows = [
                    {
                        "course_id": c1,
                        "instructor_id": inst1,
                        "title": "Spring Boot 4 Microservices",
                        "category_name": "Backend Engineering",
                        "level": "INTERMEDIATE",
                        "short_description": "REST API, RabbitMQ và PostgreSQL.",
                        "description": "Chi tiết khóa học Spring Boot.",
                        "thumbnail_url": "http://minio:9000/lms-docs/spring.png",
                        "price": 490000,
                        "is_free": False,
                        "estimated_duration_hours": 18,
                        "total_duration_seconds": 64800,
                        "skills_gained": ["Java 21", "Spring Boot 4", "RabbitMQ"],
                        "tools_used": ["Docker", "PostgreSQL"],
                        "prerequisites": ["Java Core"],
                        "what_you_will_learn": [],
                        "status": "PUBLISHED",
                        "rating_avg": 4.9,
                        "rating_count": 30,
                        "enrolled_count": 120,
                    },
                    {
                        "course_id": c2,
                        "instructor_id": inst1,
                        "title": "Java Core 21 & OOP",
                        "category_name": "Backend Engineering",
                        "level": "BEGINNER",
                        "short_description": "Nền tảng Java 21 và OOP.",
                        "description": "",
                        "thumbnail_url": None,
                        "price": 0,
                        "is_free": True,
                        "estimated_duration_hours": 12,
                        "total_duration_seconds": 0,
                        "skills_gained": ["Java 21", "OOP"],
                        "tools_used": ["Maven"],
                        "prerequisites": [],
                        "what_you_will_learn": [],
                        "status": "PUBLISHED",
                        "rating_avg": 4.8,
                        "rating_count": 50,
                        "enrolled_count": 300,
                    },
                    {
                        "course_id": c3,
                        "instructor_id": inst1,
                        "title": "Khóa học nháp",
                        "category_name": "Backend Engineering",
                        "level": "BEGINNER",
                        "short_description": "",
                        "description": "",
                        "thumbnail_url": None,
                        "price": 0,
                        "is_free": True,
                        "estimated_duration_hours": 4,
                        "total_duration_seconds": 0,
                        "skills_gained": [],
                        "tools_used": [],
                        "prerequisites": [],
                        "what_you_will_learn": [],
                        "status": "DRAFT",
                        "rating_avg": 0,
                        "rating_count": 0,
                        "enrolled_count": 0,
                    },
                ]
            elif "from chapters ch" in q:
                self._rows = [
                    {"course_id": c1, "chapter_title": "Chương 1: Spring Cloud Gateway", "lesson_title": "Cấu hình Route & CORS"},
                    {"course_id": c2, "chapter_title": "Chương 1: OOP Cơ bản", "lesson_title": "Đóng gói và Đa hình"},
                ]
            elif "from users u" in q:
                self._rows = [
                    {"user_id": inst1, "status": "ACTIVE", "email_verified_at": "2026-01-01T00:00:00Z", "full_name": "TS. Nguyễn Minh Quân"},
                    {"user_id": stu_verified, "status": "ACTIVE", "email_verified_at": "2026-01-02T00:00:00Z", "full_name": "Học Viên Thật"},
                    {"user_id": stu_unverified, "status": "PENDING_VERIFICATION", "email_verified_at": None, "full_name": "Bot Chưa Xác Thực"},
                ]
            elif "from enrollments e" in q:
                self._rows = [
                    {
                        "student_id": stu_verified,
                        "course_id": c2,
                        "enrollment_status": "ACTIVE",
                        "progress_percent": 60.0,
                        "watched_seconds": 900,
                        "completed_readings": 1,
                        "completed": False,
                    },
                    {
                        "student_id": stu_unverified,
                        "course_id": c1,
                        "enrollment_status": "ACTIVE",
                        "progress_percent": 100.0,
                        "watched_seconds": 5000,
                        "completed_readings": 0,
                        "completed": True,
                    },
                ]
            elif "from reviews" in q:
                self._rows = [
                    {"student_id": stu_verified, "course_id": c2, "rating": 5},
                    {"student_id": stu_unverified, "course_id": c1, "rating": 5},
                ]

        def fetchall(self):
            return self._rows

    class FakeConn:
        def __init__(self, dsn: str):
            self.dsn = dsn

        def cursor(self, **_kwargs):
            return FakeCursor(self.dsn)

        def close(self):
            pass

    courses, interactions, status_info = fetch_lms_training_data(connect_fn=lambda dsn, **_kw: FakeConn(dsn))
    assert status_info == {"courseDb": True, "enrollmentDb": True, "communityDb": True, "authDb": True}
    assert len(courses) == 3

    spring_course = next(c for c in courses if c.course_id == c1)
    assert spring_course.instructor == "TS. Nguyễn Minh Quân"
    assert spring_course.thumbnail_url == "http://localhost:9000/lms-docs/spring.png"
    assert spring_course.price_label == "490.000đ"
    assert "Spring Cloud Gateway" in spring_course.curriculum_text

    # Unverified account must be filtered out by anti-poisoning guard
    assert len(interactions) == 1
    assert interactions[0].student_id == stu_verified
    assert interactions[0].rating == 5
    assert interactions[0].watched_seconds == 900 + 180

    # Train Hybrid engine on real UUID catalog & verify personalized recommendation excludes enrolled UUID
    live_engine = HybridRecommenderEngine()
    live_engine.fit(courses, interactions, data_source="postgresql")
    if live_engine.artifact_path and live_engine.artifact_path.name != "hybrid-v1.0.joblib" and live_engine.artifact_path.exists():
        live_engine.artifact_path.unlink()
    assert len(live_engine.courses) == 2  # DRAFT excluded
    recs, alpha, strategy = live_engine.recommend_for_user(stu_verified, limit=4)
    assert strategy == "HYBRID_ADAPTIVE"
    assert alpha == 0.5  # n_u = 1, tau = 1.0 -> 1/(1+1) = 0.5
    assert [r.courseId for r in recs] == [c1]
    assert recs[0].thumbnailUrl == "http://localhost:9000/lms-docs/spring.png"


def test_recommendation_db_store_ddl_and_telemetry():
    executed = []

    class FakeRecCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=()):
            executed.append((sql.strip(), params))
            self._sql = sql.lower()

        def fetchall(self):
            if "from recommendation_impressions" in self._sql:
                return [{"cnt": 10}]
            if "group by action_type" in self._sql:
                return [{"action_type": "CLICK", "cnt": 4}, {"action_type": "DISMISS", "cnt": 1}]
            if "action_type = 'dismiss'" in self._sql:
                return [{"course_id": "11111111-1111-1111-1111-111111111111"}]
            return []

    class FakeRecConn:
        def cursor(self, **_kwargs):
            return FakeRecCursor()

        def commit(self):
            pass

        def close(self):
            pass

    db_store = RecommendationDbStore(dsn="postgresql://fake", connect_fn=lambda _dsn, **_kw: FakeRecConn())
    assert db_store.connected is True
    assert any("CREATE TABLE IF NOT EXISTS recommendation_impressions" in s for s, _ in executed)
    assert db_store.get_dismissed_course_ids("stu-1") == {"11111111-1111-1111-1111-111111111111"}
    stats = db_store.get_telemetry_stats()
    assert stats["totalImpressions"] == 10
    assert stats["totalClicks"] == 4
    assert stats["ctr"] == 0.4


def test_realtime_event_consumer_handlers():
    enrolled_events = []
    suspended_events = []
    sync_reasons = []

    consumer = LmsEventConsumer(
        on_enrollment_created=lambda sid, cid: enrolled_events.append((sid, cid)),
        on_course_suspended=lambda cid: suspended_events.append(cid),
        on_sync_requested=lambda r: sync_reasons.append(r),
    )
    try:
        consumer.handle_message(
            json.dumps({
                "eventType": "ENROLLMENT_CREATED",
                "payload": {"studentId": "stu-99", "courseId": "course-abc"},
            }).encode("utf-8"),
            routing_key="enrollment.created",
        )
        consumer.handle_message(
            json.dumps({
                "eventType": "COURSE_SUSPENDED",
                "payload": {"courseId": "course-xyz"},
            }).encode("utf-8"),
            routing_key="course.moderation.suspended",
        )
        assert enrolled_events == [("stu-99", "course-abc")]
        assert suspended_events == ["course-xyz"]
    finally:
        consumer.stop()


def test_empty_catalog_graceful_handling():
    empty_engine = HybridRecommenderEngine()
    metrics = empty_engine.fit([], [], data_source="postgresql_empty")
    assert metrics["catalog_coverage"] == 0.0
    items, alpha, strategy = empty_engine.recommend_for_user("stu-1", limit=4)
    assert items == []
    assert alpha == 0.0
    assert strategy == "EMPTY_CATALOG"
    rel_items, rel_strategy = empty_engine.recommend_related_courses("any-id", limit=4)
    assert rel_items == []
    assert rel_strategy == "EMPTY_CATALOG"


def test_bilingual_stopwords_compact_artifact_and_new_item_exploration_slot():
    """Verify Vietnamese stopwords, compact joblib payload (no dense m x n matrix), and exploration slot."""
    import joblib
    import numpy as np
    from app.ml_engine import _compute_item_knn_scores

    eng = HybridRecommenderEngine()
    courses = get_seed_courses() + [
        CourseRecord(
            course_id="rec-new-spring-security",
            title="Spring Boot 4 & Bảo mật Microservices với Java 21",
            category="Backend Engineering",
            level="ADVANCED",
            short_description="Bảo mật JWT, OAuth2 và Spring Boot 4 trên Java 21.",
            skills_gained=["Java 21", "Spring Boot 4", "Microservices", "PostgreSQL"],
            tools_used=["Spring Boot", "PostgreSQL", "Docker"],
            status="PUBLISHED",
        )
    ]
    eng.fit(courses, get_seed_interactions(), version_tag="test-compact-v1")
    try:
        # 1. Vietnamese stopword 'của' / 'và' should not pollute vocabulary while 'java' stays
        vocab = eng.vectorizer.vocabulary_
        assert "của" not in vocab
        assert "và" not in vocab
        assert "java" in vocab

        # 2. Compact artifact excludes dense m x n cf_pred_matrix
        payload = joblib.load(eng.artifact_path)
        assert "cf_pred_matrix" not in payload
        assert "P" in payload and "Q" in payload and "item_cf_sim" in payload

        # 3. Exploration slot guarantees relevant brand-new course enters Top-4 even with tau=1.0
        assert eng.course_idx["rec-new-spring-security"] not in eng.items_in_cf
        recs, alpha, strategy = eng.recommend_for_user("stu-001", limit=4)
        assert strategy == "HYBRID_ADAPTIVE"
        assert alpha == 0.75
        assert any(r.courseId == "rec-new-spring-security" for r in recs)

        # 4. Vectorized Item-kNN returns valid bounded non-negative scores
        preds, sim = _compute_item_knn_scores(eng.Z_matrix, k=5)
        assert preds.shape == eng.Z_matrix.shape
        assert np.all(preds >= 0.0)
        assert np.allclose(np.diag(sim), 0.0)
    finally:
        if eng.artifact_path and eng.artifact_path.exists():
            eng.artifact_path.unlink()

