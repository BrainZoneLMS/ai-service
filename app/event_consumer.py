"""Background RabbitMQ consumer for realtime LMS domain events (fail-open).

Subscribes to topic exchange `lms.events` on routing keys:
  - course.moderation.#   (COURSE_APPROVED, COURSE_SUSPENDED)
  - course.content.updated (COURSE_UPDATED)
  - enrollment.#           (ENROLLMENT_CREATED, COURSE_COMPLETED)
  - community.review.#     (COURSE_REVIEWED)
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

from . import config

try:
    import pika
except ImportError:  # pragma: no cover
    pika = None

logger = logging.getLogger("recommendation.rabbitmq")

BINDING_KEYS = (
    "course.moderation.#",
    "course.content.updated",
    "enrollment.#",
    "community.review.#",
)


def parse_event_envelope(body: bytes) -> Dict[str, Any]:
    """Extract normalized eventType + payload from LMS Transactional Outbox JSON envelope."""
    raw = json.loads(body.decode("utf-8"))
    if not isinstance(raw, dict):
        return {}
    event_type = str(raw.get("eventType") or raw.get("event_type") or "").upper()
    payload = raw.get("payload")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except Exception:
            payload = {}
    if not isinstance(payload, dict):
        payload = raw
    return {
        "eventType": event_type,
        "payload": payload,
        "aggregateId": raw.get("aggregateId") or raw.get("aggregate_id"),
    }


class LmsEventConsumer:
    """Daemon thread consumer with automatic reconnect and debounced retrain trigger."""

    def __init__(
        self,
        on_enrollment_created: Callable[[str, str], None],
        on_course_suspended: Callable[[str], None],
        on_sync_requested: Callable[[str], None],
    ) -> None:
        self._on_enrollment_created = on_enrollment_created
        self._on_course_suspended = on_course_suspended
        self._on_sync_requested = on_sync_requested
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sync_timer: Optional[threading.Timer] = None
        self._timer_lock = threading.Lock()
        self.connected: bool = False
        self.last_event_type: Optional[str] = None

    def start(self) -> None:
        if not config.RABBITMQ_ENABLED or pika is None:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="rec-rabbitmq-consumer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._timer_lock:
            if self._sync_timer is not None:
                self._sync_timer.cancel()
                self._sync_timer = None
        self.connected = False

    def _schedule_sync(self, reason: str, delay_seconds: float = 3.0) -> None:
        with self._timer_lock:
            if self._sync_timer is not None:
                self._sync_timer.cancel()
            timer = threading.Timer(delay_seconds, self._safe_sync, args=(reason,))
            timer.daemon = True
            self._sync_timer = timer
            timer.start()

    def _safe_sync(self, reason: str) -> None:
        try:
            self._on_sync_requested(reason)
        except Exception as exc:
            logger.warning("Debounced sync after %s failed: %s", reason, exc)

    def handle_message(self, body: bytes, routing_key: str = "") -> None:
        try:
            parsed = parse_event_envelope(body)
        except Exception as exc:
            logger.warning("Malformed RabbitMQ message on %s: %s", routing_key, exc)
            return

        event_type = parsed.get("eventType") or ""
        payload = parsed.get("payload") or {}
        if not event_type:
            if "suspended" in routing_key:
                event_type = "COURSE_SUSPENDED"
            elif "approved" in routing_key:
                event_type = "COURSE_APPROVED"
            elif "updated" in routing_key:
                event_type = "COURSE_UPDATED"
            elif "enrollment" in routing_key:
                event_type = "ENROLLMENT_CREATED"
            elif "review" in routing_key:
                event_type = "COURSE_REVIEWED"

        self.last_event_type = event_type or routing_key
        course_id = str(payload.get("courseId") or payload.get("course_id") or parsed.get("aggregateId") or "").strip()
        student_id = str(payload.get("studentId") or payload.get("student_id") or payload.get("userId") or "").strip()

        if event_type == "ENROLLMENT_CREATED" and student_id and course_id:
            self._on_enrollment_created(student_id, course_id)
            self._schedule_sync("ENROLLMENT_CREATED")
        elif event_type == "COURSE_SUSPENDED" and course_id:
            self._on_course_suspended(course_id)
            self._schedule_sync("COURSE_SUSPENDED")
        elif event_type in ("COURSE_APPROVED", "COURSE_UPDATED", "COURSE_COMPLETED", "COURSE_REVIEWED"):
            self._schedule_sync(event_type)

    def _run_loop(self) -> None:
        backoff = 5.0
        while not self._stop_event.is_set():
            connection = None
            try:
                params = pika.URLParameters(config.RABBITMQ_URL)
                params.socket_timeout = 3
                params.blocked_connection_timeout = 3
                connection = pika.BlockingConnection(params)
                channel = connection.channel()
                channel.exchange_declare(exchange=config.RABBITMQ_EXCHANGE, exchange_type="topic", durable=True)
                channel.queue_declare(queue=config.RABBITMQ_QUEUE, durable=True)
                for key in BINDING_KEYS:
                    channel.queue_bind(exchange=config.RABBITMQ_EXCHANGE, queue=config.RABBITMQ_QUEUE, routing_key=key)

                self.connected = True
                backoff = 5.0
                logger.info("Connected to RabbitMQ exchange=%s queue=%s", config.RABBITMQ_EXCHANGE, config.RABBITMQ_QUEUE)

                for method_frame, _properties, body in channel.consume(config.RABBITMQ_QUEUE, inactivity_timeout=2.0):
                    if self._stop_event.is_set():
                        break
                    if method_frame is None:
                        continue
                    try:
                        self.handle_message(body, routing_key=getattr(method_frame, "routing_key", ""))
                    finally:
                        channel.basic_ack(delivery_tag=method_frame.delivery_tag)
            except Exception as exc:
                self.connected = False
                logger.info("RabbitMQ consumer unavailable (%s); retrying in %.0fs", exc, backoff)
                if self._stop_event.wait(backoff):
                    break
                backoff = min(backoff * 2.0, 60.0)
            finally:
                if connection is not None:
                    try:
                        connection.close()
                    except Exception:
                        pass
