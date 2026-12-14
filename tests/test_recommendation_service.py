"""Unit & API integration tests for BrainZone LMS Recommendation Service."""

from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app, engine, store

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "UP"
    assert body["service"] == "recommendation-service"
    assert body["publishedCourses"] >= 8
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
    assert body["alphaWeight"] == 0.5  # n_u = 3, tau = 3 -> 3/(3+3) = 0.5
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
    # Spring Boot / Backend course should be top related to Java Core
    assert "rec-spring-boot-microservices" in ids


def test_telemetry_dismiss_filters_future_recommendations():
    # First fetch recommendations for a fresh student
    res1 = client.get(
        "/api/v1/recommendations/me?limit=4&placement=DASHBOARD",
        headers={"X-User-Id": "stu-telemetry-test"},
    )
    assert res1.status_code == 200
    body1 = res1.json()
    first_course = body1["items"][0]["courseId"]

    # Dismiss the first recommended course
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

    # Subsequent call must NOT return the dismissed course
    res2 = client.get(
        "/api/v1/recommendations/me?limit=4&placement=DASHBOARD",
        headers={"X-User-Id": "stu-telemetry-test"},
    )
    assert res2.status_code == 200
    ids2 = {i["courseId"] for i in res2.json()["items"]}
    assert first_course not in ids2


def test_anti_poisoning_filters_zero_watch_bot():
    # bot-fake-01 has watched_seconds=10 (<120) -> must not enter collaborative matrix
    assert "bot-fake-01" not in engine.user_idx


def test_retrain_and_metrics_endpoint():
    res = client.post("/api/v1/recommendations/retrain")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "COMPLETED"
    assert Path(body["artifactPath"]).exists()
    metrics = body["offlineMetrics"]
    for key in ("precision_at_k", "recall_at_k", "ndcg_at_k", "catalog_coverage"):
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0

    m_res = client.get("/api/v1/recommendations/metrics")
    assert m_res.status_code == 200
    assert "telemetry" in m_res.json()


def test_onboarding_cold_start_and_item_cold_start():
    # Onboarding interests for n_u = 0 -> COLD_START_ONBOARDING_CB
    res = client.get("/api/v1/recommendations/me?limit=3&interests=python%20scikit-learn%20tfidf")
    assert res.status_code == 200
    body = res.json()
    assert body["strategy"] == "COLD_START_ONBOARDING_CB"
    assert body["alphaWeight"] == 0.0
    assert body["items"][0]["courseId"] == "rec-python-scikit"

    # Negative-rated course (rating <= 2) must NOT increment n_u even if progress >= 10%
    from app.ml_engine import HybridRecommenderEngine
    from app.schemas import CourseRecord, InteractionRecord
    from app.seed_data import get_seed_courses, get_seed_interactions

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
        InteractionRecord(student_id="stu-disliked", course_id="rec-java-core-oop", progress_percent=50, watched_seconds=1000, rating=2)
    ]
    eng.fit(courses, inters)
    # Disliked course has z_ui = 0 -> n_u must be 0
    assert eng.user_deep_counts.get("stu-disliked", 0) == 0
    # Brand new course has 0 interactions -> not in I_CF -> Item Cold-Start branch
    assert eng.course_idx["rec-brand-new-java"] not in eng.items_in_cf
    items, alpha, strategy = eng.recommend_for_user("stu-001", limit=5)
    assert strategy == "HYBRID_ADAPTIVE"
    assert any(i.courseId == "rec-brand-new-java" for i in items)

