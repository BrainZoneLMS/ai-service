"""PostgreSQL repository for reading live LMS data and persisting recommendation_db tables.

Reads live training features from:
  - course_db (courses, categories, chapters, lessons)
  - enrollment_db (enrollments, lesson_progress, course_completions)
  - community_db (reviews)
  - auth_db (user_profiles for instructor names, users for verified-account anti-poisoning)

Persists dedicated tables in recommendation_db (matching Report Chapter III):
  - course_feature_snapshots
  - interaction_snapshots
  - recommendation_impressions
  - recommendation_interactions
  - model_artifacts
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import logging
import math
import threading
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from . import config
from .schemas import CourseRecord, InteractionRecord, TelemetryEventRequest

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
    from psycopg2.pool import ThreadedConnectionPool
except ImportError:  # pragma: no cover
    psycopg2 = None
    RealDictCursor = None
    ThreadedConnectionPool = None

logger = logging.getLogger("recommendation.db")

LEVEL_LABELS: Dict[str, str] = {
    "BEGINNER": "Cơ bản",
    "INTERMEDIATE": "Trung cấp",
    "ADVANCED": "Nâng cao",
    "ALL_LEVELS": "Mọi cấp độ",
}

CATEGORY_ACCENTS: List[Tuple[Tuple[str, ...], str]] = [
    (("backend", "java", "spring", "microservice", "api"), "from-[#0B4B52] to-[#136F78]"),
    (("dữ liệu", "database", "sql", "postgres", "redis"), "from-[#1D4E89] to-[#2B6CB0]"),
    (("devops", "docker", "cloud", "hạ tầng", "kubernetes"), "from-[#0F766E] to-[#14B8A6]"),
    (("frontend", "react", "web", "ui", "ux", "mobile"), "from-[#9A3412] to-[#C2410C]"),
    (("trí tuệ", "ai", "học máy", "machine learning", "python", "data"), "from-[#312E81] to-[#4338CA]"),
    (("kiến trúc", "system", "security", "bảo mật"), "from-[#1E293B] to-[#334155]"),
]


def _pick_accent_bg(category: str, title: str) -> str:
    haystack = f"{category} {title}".lower()
    for keywords, gradient in CATEGORY_ACCENTS:
        if any(kw in haystack for kw in keywords):
            return gradient
    return "from-[#0B4B52] to-[#115E59]"


def _parse_json_str_list(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        try:
            raw = json.loads(stripped)
        except Exception:
            return [s.strip() for s in stripped.split(",") if s.strip()]
    if isinstance(raw, (list, tuple)):
        out: List[str] = []
        for item in raw:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, dict):
                val = item.get("name") or item.get("label") or item.get("title")
                if isinstance(val, str) and val.strip():
                    out.append(val.strip())
        return out
    return []


def _format_price_label(is_free: bool, price: Any) -> Tuple[bool, str]:
    try:
        numeric_price = float(price or 0)
    except (TypeError, ValueError):
        numeric_price = 0.0
    if is_free or numeric_price <= 0:
        return True, "Miễn phí"
    formatted = f"{int(round(numeric_price)):,}".replace(",", ".")
    return False, f"{formatted}đ"


def _normalize_thumbnail_url(raw: Optional[str]) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    url = raw.strip()
    if not url:
        return None
    if "http://minio:9000" in url:
        url = url.replace("http://minio:9000", config.MINIO_PUBLIC_URL)
    elif "https://minio:9000" in url:
        url = url.replace("https://minio:9000", config.MINIO_PUBLIC_URL)
    return url


def _connect(dsn: str, connect_fn: Optional[Callable[..., Any]] = None):
    if connect_fn is not None:
        return connect_fn(dsn, connect_timeout=config.DB_CONNECT_TIMEOUT)
    if psycopg2 is None:
        raise RuntimeError("psycopg2 is not installed")
    return psycopg2.connect(dsn, connect_timeout=config.DB_CONNECT_TIMEOUT)


def _query_dicts_on_conn(
    conn: Any,
    query: str,
    params: Tuple[Any, ...] = (),
    use_real_dict: bool = True,
) -> List[Dict[str, Any]]:
    cur_kwargs = {"cursor_factory": RealDictCursor} if (use_real_dict and RealDictCursor is not None) else {}
    with conn.cursor(**cur_kwargs) as cur:
        cur.execute(query, params)
        rows = cur.fetchall()
        if not rows:
            return []
        if isinstance(rows[0], dict):
            return [dict(r) for r in rows]
        cols = [desc[0] for desc in cur.description]
        return [dict(zip(cols, r)) for r in rows]


def _fetch_all_dicts(dsn: str, query: str, params: Tuple[Any, ...] = (), connect_fn=None) -> List[Dict[str, Any]]:
    conn = _connect(dsn, connect_fn=connect_fn)
    try:
        return _query_dicts_on_conn(conn, query, params, use_real_dict=(connect_fn is None))
    finally:
        conn.close()


def fetch_lms_training_data(
    connect_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[List[CourseRecord], List[InteractionRecord], Dict[str, Any]]:
    """Load real courses, curriculum, instructor profiles, enrollments & reviews from LMS PostgreSQL DBs.

    Raises an exception if course_db is unreachable so the caller can decide whether to fallback.
    Secondary DBs (auth_db, enrollment_db, community_db) degrade gracefully if temporarily offline.
    """
    status_info: Dict[str, Any] = {
        "courseDb": False,
        "enrollmentDb": False,
        "communityDb": False,
        "authDb": False,
    }

    # 1. Course catalog + categories (required source)
    course_rows = _fetch_all_dicts(
        config.COURSE_DB_DSN,
        """
        SELECT
            c.course_id::text AS course_id,
            c.instructor_id::text AS instructor_id,
            c.title,
            COALESCE(cat.name, 'Chuyên đề') AS category_name,
            COALESCE(c.level, 'INTERMEDIATE') AS level,
            COALESCE(c.short_description, '') AS short_description,
            COALESCE(c.description, '') AS description,
            c.thumbnail_url,
            c.price,
            c.is_free,
            c.estimated_duration_hours,
            COALESCE(c.total_duration_seconds, 0) AS total_duration_seconds,
            c.skills_gained,
            c.tools_used,
            c.prerequisites,
            c.what_you_will_learn,
            c.status,
            COALESCE(c.rating_avg, 0.0) AS rating_avg,
            COALESCE(c.rating_count, 0) AS rating_count,
            COALESCE(c.enrolled_count, 0) AS enrolled_count
        FROM courses c
        LEFT JOIN categories cat ON cat.category_id = c.category_id
        WHERE c.deleted_at IS NULL
        ORDER BY c.created_at DESC
        """,
        connect_fn=connect_fn,
    )
    status_info["courseDb"] = True

    # 1b. Curriculum titles (chapters + lessons) to enrich TF-IDF content features
    curriculum_by_course: Dict[str, List[str]] = {}
    try:
        curr_rows = _fetch_all_dicts(
            config.COURSE_DB_DSN,
            """
            SELECT
                ch.course_id::text AS course_id,
                ch.title AS chapter_title,
                l.title AS lesson_title
            FROM chapters ch
            LEFT JOIN lessons l ON l.chapter_id = ch.chapter_id
            ORDER BY ch.sort_order ASC, l.sort_order ASC
            """,
            connect_fn=connect_fn,
        )
        for row in curr_rows:
            cid = row.get("course_id")
            if not cid:
                continue
            bucket = curriculum_by_course.setdefault(cid, [])
            ch_t = (row.get("chapter_title") or "").strip()
            ls_t = (row.get("lesson_title") or "").strip()
            if ch_t and ch_t not in bucket:
                bucket.append(ch_t)
            if ls_t:
                bucket.append(ls_t)
    except Exception as exc:
        logger.warning("Could not fetch chapters/lessons from course_db: %s", exc)

    # 2. Instructor names & verified users from auth_db (best-effort)
    instructor_names: Dict[str, str] = {}
    verified_users: Optional[Set[str]] = None
    try:
        profile_rows = _fetch_all_dicts(
            config.AUTH_DB_DSN,
            """
            SELECT
                u.user_id::text AS user_id,
                u.status,
                u.email_verified_at,
                COALESCE(p.full_name, '') AS full_name
            FROM users u
            LEFT JOIN user_profiles p ON p.user_id = u.user_id
            """,
            connect_fn=connect_fn,
        )
        verified_users = set()
        for row in profile_rows:
            uid = row.get("user_id")
            if not uid:
                continue
            full_name = (row.get("full_name") or "").strip()
            if full_name:
                instructor_names[uid] = full_name
            if row.get("status") == "ACTIVE" and row.get("email_verified_at") is not None:
                verified_users.add(uid)
        status_info["authDb"] = True
    except Exception as exc:
        logger.warning("Could not read auth_db (falling back to default instructor names): %s", exc)

    # Build CourseRecord list
    courses: List[CourseRecord] = []
    valid_levels = {"BEGINNER", "INTERMEDIATE", "ADVANCED", "ALL_LEVELS"}
    valid_statuses = {"DRAFT", "PENDING_REVIEW", "PUBLISHED", "SUSPENDED", "REJECTED"}

    for row in course_rows:
        cid = str(row["course_id"])
        raw_level = str(row.get("level") or "INTERMEDIATE").upper()
        level = raw_level if raw_level in valid_levels else "INTERMEDIATE"
        raw_status = str(row.get("status") or "DRAFT").upper()
        status = raw_status if raw_status in valid_statuses else "DRAFT"

        est_hours = row.get("estimated_duration_hours")
        if not est_hours or int(est_hours) <= 0:
            total_sec = int(row.get("total_duration_seconds") or 0)
            est_hours = max(1, math.ceil(total_sec / 3600)) if total_sec > 0 else 6

        is_free, price_label = _format_price_label(bool(row.get("is_free", True)), row.get("price"))
        category = str(row.get("category_name") or "Chuyên đề")
        title = str(row.get("title") or "Khóa học BrainZone")
        instructor = instructor_names.get(str(row.get("instructor_id") or ""), "Giảng viên BrainZone")

        skills = _parse_json_str_list(row.get("skills_gained"))
        tools = _parse_json_str_list(row.get("tools_used"))
        prereqs = _parse_json_str_list(row.get("prerequisites"))
        if not skills:
            skills = _parse_json_str_list(row.get("what_you_will_learn"))[:3]

        courses.append(
            CourseRecord(
                course_id=cid,
                title=title,
                category=category,
                level=level,
                level_label=LEVEL_LABELS.get(level, "Trung cấp"),
                instructor=instructor,
                short_description=str(row.get("short_description") or ""),
                description=str(row.get("description") or ""),
                curriculum_text=" ".join(curriculum_by_course.get(cid, [])),
                thumbnail_url=_normalize_thumbnail_url(row.get("thumbnail_url")),
                skills_gained=skills,
                tools_used=tools,
                prerequisites=prereqs,
                status=status,
                rating_avg=round(float(row.get("rating_avg") or 0.0), 2),
                rating_count=int(row.get("rating_count") or 0),
                enrolled_count=int(row.get("enrolled_count") or 0),
                estimated_hours=int(est_hours),
                is_free=is_free,
                price_label=price_label,
                accent_bg=_pick_accent_bg(category, title),
            )
        )

    # 3. Enrollments + lesson_progress + course_completions from enrollment_db (best-effort)
    interaction_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    try:
        enroll_rows = _fetch_all_dicts(
            config.ENROLLMENT_DB_DSN,
            """
            SELECT
                e.student_id::text AS student_id,
                e.course_id::text AS course_id,
                e.status AS enrollment_status,
                COALESCE(e.progress_percent, 0.0) AS progress_percent,
                COALESCE(lp_agg.total_watched_seconds, 0) AS watched_seconds,
                COALESCE(lp_agg.completed_readings, 0) AS completed_readings,
                (e.status = 'COMPLETED' OR cc.id IS NOT NULL) AS completed
            FROM enrollments e
            LEFT JOIN (
                SELECT
                    enrollment_id,
                    SUM(COALESCE(watched_seconds, 0)) AS total_watched_seconds,
                    COUNT(*) FILTER (WHERE lesson_type = 'READING' AND status = 'COMPLETED') AS completed_readings
                FROM lesson_progress
                GROUP BY enrollment_id
            ) lp_agg ON lp_agg.enrollment_id = e.id
            LEFT JOIN course_completions cc ON cc.enrollment_id = e.id
            WHERE e.status <> 'CANCELLED'
            """,
            connect_fn=connect_fn,
        )
        for row in enroll_rows:
            sid = str(row["student_id"])
            cid = str(row["course_id"])
            # Data poisoning guard: ignore unverified accounts when auth_db was loaded with verified users
            if verified_users is not None and len(verified_users) > 0 and sid not in verified_users:
                continue
            watched = int(row.get("watched_seconds") or 0)
            completed_readings = int(row.get("completed_readings") or 0)
            effective_watched = watched + completed_readings * config.READING_COMPLETED_SECONDS_EQUIV
            interaction_map[(sid, cid)] = {
                "student_id": sid,
                "course_id": cid,
                "progress_percent": float(row.get("progress_percent") or 0.0),
                "watched_seconds": effective_watched,
                "completed": bool(row.get("completed", False)),
                "rating": None,
            }
        status_info["enrollmentDb"] = True
    except Exception as exc:
        logger.warning("Could not read enrollment_db: %s", exc)

    # 4. Explicit reviews from community_db (best-effort)
    try:
        review_rows = _fetch_all_dicts(
            config.COMMUNITY_DB_DSN,
            """
            SELECT
                student_id::text AS student_id,
                course_id::text AS course_id,
                rating
            FROM reviews
            WHERE is_deleted = false
            """,
            connect_fn=connect_fn,
        )
        for row in review_rows:
            sid = str(row["student_id"])
            cid = str(row["course_id"])
            if verified_users is not None and len(verified_users) > 0 and sid not in verified_users:
                continue
            rating_val = int(row["rating"])
            key = (sid, cid)
            if key in interaction_map:
                interaction_map[key]["rating"] = rating_val
            else:
                # Review exists without enrollment row (fallback if enrollment_db offline)
                interaction_map[key] = {
                    "student_id": sid,
                    "course_id": cid,
                    "progress_percent": 25.0,
                    "watched_seconds": config.MIN_WATCHED_SECONDS_TRUST,
                    "completed": False,
                    "rating": rating_val,
                }
        status_info["communityDb"] = True
    except Exception as exc:
        logger.warning("Could not read community_db: %s", exc)

    interactions = [InteractionRecord(**data) for data in interaction_map.values()]
    return courses, interactions, status_info


RECOMMENDATION_DB_DDL = """
CREATE TABLE IF NOT EXISTS course_feature_snapshots (
    course_id VARCHAR(64) PRIMARY KEY,
    title VARCHAR(255) NOT NULL,
    category VARCHAR(120) NOT NULL,
    level VARCHAR(20) NOT NULL,
    status VARCHAR(20) NOT NULL,
    rating_avg DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    rating_count INTEGER NOT NULL DEFAULT 0,
    enrolled_count INTEGER NOT NULL DEFAULT 0,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    synced_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS interaction_snapshots (
    student_id VARCHAR(64) NOT NULL,
    course_id VARCHAR(64) NOT NULL,
    progress_percent DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    watched_seconds INTEGER NOT NULL DEFAULT 0,
    completed BOOLEAN NOT NULL DEFAULT FALSE,
    rating SMALLINT,
    synced_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (student_id, course_id)
);

CREATE TABLE IF NOT EXISTS recommendation_impressions (
    impression_id VARCHAR(64) PRIMARY KEY,
    student_id VARCHAR(64),
    placement VARCHAR(40) NOT NULL,
    source_course_id VARCHAR(64),
    recommended_course_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    model_version VARCHAR(64) NOT NULL,
    experiment_group VARCHAR(32) NOT NULL DEFAULT 'TREATMENT',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS recommendation_interactions (
    interaction_id VARCHAR(64) PRIMARY KEY,
    impression_id VARCHAR(64),
    student_id VARCHAR(64),
    course_id VARCHAR(64) NOT NULL,
    rank_position INTEGER NOT NULL DEFAULT 1,
    action_type VARCHAR(32) NOT NULL,
    placement VARCHAR(40) NOT NULL DEFAULT 'HOME',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_rec_interactions_student_action
    ON recommendation_interactions (student_id, action_type);

CREATE TABLE IF NOT EXISTS model_artifacts (
    model_version VARCHAR(64) PRIMARY KEY,
    algorithm_type VARCHAR(64) NOT NULL,
    storage_uri TEXT NOT NULL,
    hyperparameters JSONB NOT NULL DEFAULT '{}'::jsonb,
    offline_metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    status VARCHAR(20) NOT NULL DEFAULT 'ACTIVE',
    trained_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


class RecommendationDbStore:
    """Dedicated PostgreSQL store for recommendation_db with connection pooling (gracefully degrades if offline)."""

    def __init__(self, dsn: Optional[str] = None, connect_fn: Optional[Callable[..., Any]] = None) -> None:
        self.dsn = dsn or config.RECOMMENDATION_DB_DSN
        self._connect_fn = connect_fn
        self._pool: Optional[Any] = None
        self._pool_lock = threading.Lock()
        self.connected: bool = False
        if config.DB_SYNC_ENABLED or connect_fn is not None:
            self.ensure_schema()

    def _ensure_pool(self) -> Optional[Any]:
        if self._connect_fn is not None or ThreadedConnectionPool is None:
            return None
        if self._pool is not None:
            return self._pool
        with self._pool_lock:
            if self._pool is None:
                self._pool = ThreadedConnectionPool(
                    minconn=max(1, config.DB_POOL_MIN_CONN),
                    maxconn=max(2, config.DB_POOL_MAX_CONN),
                    dsn=self.dsn,
                    connect_timeout=config.DB_CONNECT_TIMEOUT,
                )
        return self._pool

    @contextmanager
    def _connection(self):
        if self._connect_fn is not None:
            conn = _connect(self.dsn, connect_fn=self._connect_fn)
            try:
                yield conn
            finally:
                conn.close()
            return

        pool = self._ensure_pool()
        if pool is None:
            conn = _connect(self.dsn, connect_fn=None)
            try:
                yield conn
            finally:
                conn.close()
            return

        conn = pool.getconn()
        broken = False
        try:
            yield conn
        except Exception:
            broken = bool(getattr(conn, "closed", 0))
            if not broken:
                try:
                    conn.rollback()
                except Exception:
                    broken = True
            raise
        finally:
            try:
                pool.putconn(conn, close=broken or bool(getattr(conn, "closed", 0)))
            except Exception:
                pass

    def close(self) -> None:
        with self._pool_lock:
            if self._pool is not None:
                try:
                    self._pool.closeall()
                except Exception:
                    pass
                self._pool = None

    def ensure_schema(self) -> bool:
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(RECOMMENDATION_DB_DDL)
                conn.commit()
            self.connected = True
            return True
        except Exception as exc:
            self.connected = False
            logger.info("recommendation_db unavailable (using in-memory telemetry fallback): %s", exc)
            return False

    def sync_snapshots(
        self,
        courses: Sequence[CourseRecord],
        interactions: Sequence[InteractionRecord],
    ) -> bool:
        if not self.connected and not self.ensure_schema():
            return False
        try:
            with self._connection() as conn:
                now = datetime.now(timezone.utc)
                with conn.cursor() as cur:
                    for c in courses:
                        cur.execute(
                            """
                            INSERT INTO course_feature_snapshots
                                (course_id, title, category, level, status, rating_avg, rating_count, enrolled_count, metadata, synced_at)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                            ON CONFLICT (course_id) DO UPDATE SET
                                title = EXCLUDED.title,
                                category = EXCLUDED.category,
                                level = EXCLUDED.level,
                                status = EXCLUDED.status,
                                rating_avg = EXCLUDED.rating_avg,
                                rating_count = EXCLUDED.rating_count,
                                enrolled_count = EXCLUDED.enrolled_count,
                                metadata = EXCLUDED.metadata,
                                synced_at = EXCLUDED.synced_at
                            """,
                            (
                                c.course_id,
                                c.title,
                                c.category,
                                c.level,
                                c.status,
                                c.rating_avg,
                                c.rating_count,
                                c.enrolled_count,
                                json.dumps(
                                    {
                                        "skills_gained": c.skills_gained,
                                        "tools_used": c.tools_used,
                                        "prerequisites": c.prerequisites,
                                        "thumbnail_url": c.thumbnail_url,
                                    },
                                    ensure_ascii=False,
                                ),
                                now,
                            ),
                        )
                    for inter in interactions:
                        cur.execute(
                            """
                            INSERT INTO interaction_snapshots
                                (student_id, course_id, progress_percent, watched_seconds, completed, rating, synced_at)
                            VALUES (%s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT (student_id, course_id) DO UPDATE SET
                                progress_percent = EXCLUDED.progress_percent,
                                watched_seconds = EXCLUDED.watched_seconds,
                                completed = EXCLUDED.completed,
                                rating = EXCLUDED.rating,
                                synced_at = EXCLUDED.synced_at
                            """,
                            (
                                inter.student_id,
                                inter.course_id,
                                inter.progress_percent,
                                inter.watched_seconds,
                                inter.completed,
                                inter.rating,
                                now,
                            ),
                        )
                conn.commit()
            return True
        except Exception as exc:
            logger.warning("Failed to sync snapshots to recommendation_db: %s", exc)
            return False

    def record_model_artifact(
        self,
        model_version: str,
        storage_uri: str,
        hyperparameters: Dict[str, Any],
        offline_metrics: Dict[str, Any],
        trained_at: datetime,
        algorithm_type: str = "HYBRID_TFIDF_ALS_KNN",
    ) -> bool:
        if not self.connected:
            return False
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("UPDATE model_artifacts SET status = 'ARCHIVED' WHERE status = 'ACTIVE'")
                    cur.execute(
                        """
                        INSERT INTO model_artifacts
                            (model_version, algorithm_type, storage_uri, hyperparameters, offline_metrics, status, trained_at)
                        VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, 'ACTIVE', %s)
                        ON CONFLICT (model_version) DO UPDATE SET
                            storage_uri = EXCLUDED.storage_uri,
                            hyperparameters = EXCLUDED.hyperparameters,
                            offline_metrics = EXCLUDED.offline_metrics,
                            status = 'ACTIVE',
                            trained_at = EXCLUDED.trained_at
                        """,
                        (
                            model_version,
                            algorithm_type,
                            storage_uri,
                            json.dumps(hyperparameters),
                            json.dumps(offline_metrics),
                            trained_at,
                        ),
                    )
                conn.commit()
            return True
        except Exception as exc:
            logger.warning("Failed to persist model_artifacts row: %s", exc)
            return False

    def save_impression(
        self,
        impression_id: str,
        student_id: Optional[str],
        placement: str,
        recommended_ids: List[str],
        model_version: str,
        source_course_id: Optional[str] = None,
        created_at: Optional[datetime] = None,
    ) -> bool:
        if not self.connected:
            return False
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO recommendation_impressions
                            (impression_id, student_id, placement, source_course_id, recommended_course_ids, model_version, created_at)
                        VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s)
                        ON CONFLICT (impression_id) DO NOTHING
                        """,
                        (
                            impression_id,
                            student_id,
                            placement,
                            source_course_id,
                            json.dumps(recommended_ids),
                            model_version,
                            created_at or datetime.now(timezone.utc),
                        ),
                    )
                conn.commit()
            return True
        except Exception as exc:
            logger.warning("Failed to persist impression: %s", exc)
            return False

    def save_interaction(
        self,
        interaction_id: str,
        event: TelemetryEventRequest,
        created_at: datetime,
    ) -> bool:
        if not self.connected:
            return False
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO recommendation_interactions
                            (interaction_id, impression_id, student_id, course_id, rank_position, action_type, placement, created_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            interaction_id,
                            event.impressionId,
                            event.studentId or "guest",
                            event.courseId,
                            event.rankPosition,
                            event.actionType,
                            event.placement,
                            created_at,
                        ),
                    )
                conn.commit()
            return True
        except Exception as exc:
            logger.warning("Failed to persist interaction: %s", exc)
            return False

    def get_dismissed_course_ids(self, student_key: str) -> Set[str]:
        if not self.connected:
            return set()
        try:
            with self._connection() as conn:
                rows = _query_dicts_on_conn(
                    conn,
                    """
                    SELECT DISTINCT course_id
                    FROM recommendation_interactions
                    WHERE student_id = %s AND action_type = 'DISMISS'
                    """,
                    (student_key,),
                    use_real_dict=(self._connect_fn is None),
                )
            return {str(r["course_id"]) for r in rows if r.get("course_id")}
        except Exception as exc:
            logger.warning("Failed to fetch dismissed courses from recommendation_db: %s", exc)
            return set()

    def get_telemetry_stats(self) -> Optional[Dict[str, Any]]:
        if not self.connected:
            return None
        try:
            with self._connection() as conn:
                use_real_dict = self._connect_fn is None
                imp_rows = _query_dicts_on_conn(
                    conn,
                    "SELECT COUNT(*) AS cnt FROM recommendation_impressions",
                    use_real_dict=use_real_dict,
                )
                int_rows = _query_dicts_on_conn(
                    conn,
                    """
                    SELECT action_type, COUNT(*) AS cnt
                    FROM recommendation_interactions
                    GROUP BY action_type
                    """,
                    use_real_dict=use_real_dict,
                )
            total_imp = int(imp_rows[0]["cnt"]) if imp_rows else 0
            counts = {r["action_type"]: int(r["cnt"]) for r in int_rows}
            clicks = counts.get("CLICK", 0)
            dismisses = counts.get("DISMISS", 0)
            enrolls = counts.get("ENROLL_ATTRIBUTED", 0)
            return {
                "totalImpressions": total_imp,
                "totalClicks": clicks,
                "totalDismisses": dismisses,
                "totalEnrollAttributed": enrolls,
                "ctr": round(clicks / total_imp, 4) if total_imp > 0 else 0.0,
            }
        except Exception as exc:
            logger.warning("Failed to query telemetry stats from recommendation_db: %s", exc)
            return None
