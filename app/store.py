"""Telemetry, Dismissed-list & Optional Redis Cache Store."""

from datetime import datetime, timezone
from typing import Dict, List, Optional, Set
import json
import uuid

from . import config
from .schemas import TelemetryEventRequest

try:
    import redis as redis_lib
except ImportError:
    redis_lib = None


class TelemetryAndCacheStore:
    def __init__(self) -> None:
        self.impressions: List[dict] = []
        self.interactions: List[dict] = []
        self.dismissed_by_user: Dict[str, Set[str]] = {}
        self._mem_cache: Dict[str, str] = {}
        self._redis = None

        if config.REDIS_URL and redis_lib is not None:
            try:
                client = redis_lib.from_url(config.REDIS_URL, decode_responses=True, socket_connect_timeout=1)
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    def record_impression(
        self,
        student_id: Optional[str],
        placement: str,
        recommended_ids: List[str],
        model_version: str,
        source_course_id: Optional[str] = None,
    ) -> str:
        impression_id = str(uuid.uuid4())
        self.impressions.append({
            "impression_id": impression_id,
            "student_id": student_id,
            "placement": placement,
            "source_course_id": source_course_id,
            "recommended_course_ids": recommended_ids,
            "model_version": model_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
        })
        return impression_id

    def record_telemetry(self, event: TelemetryEventRequest) -> tuple[str, datetime]:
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
            self.dismissed_by_user.setdefault(key, set()).add(event.courseId)
            self.invalidate_user_cache(key)
        return event_id, now

    def get_dismissed(self, student_id: Optional[str]) -> Set[str]:
        return set(self.dismissed_by_user.get(student_id or "guest", set()))

    def cache_set(self, key: str, value: dict) -> None:
        raw = json.dumps(value, default=str)
        if self._redis is not None:
            try:
                self._redis.setex(key, config.CACHE_TTL_SECONDS, raw)
                return
            except Exception:
                pass
        self._mem_cache[key] = raw

    def cache_get(self, key: str) -> Optional[dict]:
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

    def stats(self) -> dict:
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
            "redisConnected": self._redis is not None,
        }
