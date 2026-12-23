"""Telemetry, Dismissed-list, PostgreSQL (recommendation_db) & Redis Cache Store."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
import json
import time
import uuid

from . import config
from .db_repository import RecommendationDbStore
from .schemas import TelemetryEventRequest

try:
    import redis as redis_lib
except ImportError:  # pragma: no cover
    redis_lib = None


class TelemetryAndCacheStore:
    def __init__(self, db_store: Optional[RecommendationDbStore] = None) -> None:
        self.impressions: List[dict] = []
        self.interactions: List[dict] = []
        self.dismissed_by_user: Dict[str, Set[str]] = {}
        self._dismissed_loaded_at: Dict[str, float] = {}
        self._mem_cache: Dict[str, str] = {}
        self._redis = None
        self.db_store: RecommendationDbStore = db_store or RecommendationDbStore()

        if config.REDIS_URL and redis_lib is not None:
            try:
                client = redis_lib.from_url(config.REDIS_URL, decode_responses=True, socket_connect_timeout=1)
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    @staticmethod
    def new_impression_id() -> str:
        return str(uuid.uuid4())

    def record_impression(
        self,
        student_id: Optional[str],
        placement: str,
        recommended_ids: List[str],
        model_version: str,
        source_course_id: Optional[str] = None,
        impression_id: Optional[str] = None,
    ) -> str:
        imp_id = impression_id or self.new_impression_id()
        now = datetime.now(timezone.utc)
        self.impressions.append({
            "impression_id": imp_id,
            "student_id": student_id,
            "placement": placement,
            "source_course_id": source_course_id,
            "recommended_course_ids": recommended_ids,
            "model_version": model_version,
            "created_at": now.isoformat(),
        })
        self.db_store.save_impression(
            impression_id=imp_id,
            student_id=student_id,
            placement=placement,
            recommended_ids=recommended_ids,
            model_version=model_version,
            source_course_id=source_course_id,
            created_at=now,
        )
        return imp_id

    def prepare_telemetry(self, event: TelemetryEventRequest) -> Tuple[str, datetime]:
        """Update in-memory/cache state immediately; caller may persist DB row in a background task."""
        event_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        self.interactions.append({
            "event_id": event_id,
            "impression_id": event.impressionId,
            "student_id": event.studentId,
            "course_id": event.courseId,
            "rank_position": event.rankPosition,
            "action_type": event.actionType,
            "placement": event.placement,
            "created_at": now.isoformat(),
        })
        if event.actionType == "DISMISS":
            key = event.studentId or "guest"
            dismissed = self.dismissed_by_user.setdefault(key, set())
            dismissed.add(event.courseId)
            self._dismissed_loaded_at[key] = time.monotonic()
            self._cache_dismissed_in_redis(key, dismissed)
            self.invalidate_user_cache(key)
        return event_id, now

    def persist_telemetry(self, event_id: str, event: TelemetryEventRequest, created_at: datetime) -> None:
        self.db_store.save_interaction(interaction_id=event_id, event=event, created_at=created_at)

    def record_telemetry(self, event: TelemetryEventRequest) -> Tuple[str, datetime]:
        event_id, now = self.prepare_telemetry(event)
        self.persist_telemetry(event_id, event, now)
        return event_id, now

    def _cache_dismissed_in_redis(self, user_key: str, course_ids: Set[str]) -> None:
        if self._redis is None:
            return
        try:
            self._redis.setex(
                f"rec:dismissed:{user_key}",
                config.DISMISSED_CACHE_TTL_SECONDS,
                json.dumps(sorted(course_ids)),
            )
        except Exception:
            pass

    def get_dismissed(self, student_id: Optional[str]) -> Set[str]:
        key = student_id or "guest"
        now = time.monotonic()
        cached_ts = self._dismissed_loaded_at.get(key)
        if cached_ts is not None and (now - cached_ts) < config.DISMISSED_CACHE_TTL_SECONDS:
            return set(self.dismissed_by_user.get(key, set()))

        if self._redis is not None:
            try:
                raw = self._redis.get(f"rec:dismissed:{key}")
                if raw is not None:
                    parsed = set(json.loads(raw))
                    merged = parsed | self.dismissed_by_user.get(key, set())
                    self.dismissed_by_user[key] = merged
                    self._dismissed_loaded_at[key] = now
                    return set(merged)
            except Exception:
                pass

        dismissed = set(self.dismissed_by_user.get(key, set()))
        db_dismissed = self.db_store.get_dismissed_course_ids(key)
        if db_dismissed:
            dismissed |= db_dismissed
        self.dismissed_by_user[key] = dismissed
        self._dismissed_loaded_at[key] = now
        self._cache_dismissed_in_redis(key, dismissed)
        return set(dismissed)

    def cache_set(self, key: str, value: Dict[str, Any], ttl_seconds: Optional[int] = None) -> None:
        raw = json.dumps(value, default=str, ensure_ascii=False)
        ttl = ttl_seconds or config.CACHE_TTL_SECONDS
        if self._redis is not None:
            try:
                self._redis.setex(key, ttl, raw)
                return
            except Exception:
                pass
        self._mem_cache[key] = raw

    def cache_get(self, key: str) -> Optional[Dict[str, Any]]:
        raw = None
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
            except Exception:
                raw = None
        if raw is None:
            raw = self._mem_cache.get(key)
        return json.loads(raw) if raw else None

    def invalidate_user_cache(self, user_key: str) -> None:
        prefix = f"rec:user:{user_key}:"
        for k in [k for k in self._mem_cache if k.startswith(prefix)]:
            self._mem_cache.pop(k, None)
        if self._redis is not None:
            try:
                for k in self._redis.scan_iter(f"{prefix}*"):
                    self._redis.delete(k)
            except Exception:
                pass

    def clear_all_cache(self) -> None:
        self._mem_cache.clear()
        if self._redis is not None:
            try:
                for k in self._redis.scan_iter("rec:*"):
                    self._redis.delete(k)
            except Exception:
                pass

    def stats(self) -> Dict[str, Any]:
        db_stats = self.db_store.get_telemetry_stats()
        if db_stats is not None:
            return {
                **db_stats,
                "dbConnected": self.db_store.connected,
                "redisConnected": self._redis is not None,
            }
        clicks = sum(1 for e in self.interactions if e["action_type"] == "CLICK")
        dismisses = sum(1 for e in self.interactions if e["action_type"] == "DISMISS")
        enrolls = sum(1 for e in self.interactions if e["action_type"] == "ENROLL_ATTRIBUTED")
        total_imp = len(self.impressions)
        return {
            "totalImpressions": total_imp,
            "totalClicks": clicks,
            "totalDismisses": dismisses,
            "totalEnrollAttributed": enrolls,
            "ctr": round(clicks / total_imp, 4) if total_imp > 0 else 0.0,
            "dbConnected": self.db_store.connected,
            "redisConnected": self._redis is not None,
        }
