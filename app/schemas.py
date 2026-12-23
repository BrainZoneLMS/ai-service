"""Pydantic contracts for Recommendation API & Telemetry logging."""

from datetime import datetime
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class CourseRecord(BaseModel):
    course_id: str
    title: str
    category: str
    level: Literal["BEGINNER", "INTERMEDIATE", "ADVANCED", "ALL_LEVELS"] = "INTERMEDIATE"
    level_label: str = "Trung cấp"
    instructor: str = "Giảng viên BrainZone"
    short_description: str = ""
    description: str = ""
    curriculum_text: str = ""
    thumbnail_url: Optional[str] = None
    skills_gained: List[str] = Field(default_factory=list)
    tools_used: List[str] = Field(default_factory=list)
    prerequisites: List[str] = Field(default_factory=list)
    status: Literal["DRAFT", "PENDING_REVIEW", "PUBLISHED", "SUSPENDED", "REJECTED"] = "PUBLISHED"
    rating_avg: float = 0.0
    rating_count: int = 0
    enrolled_count: int = 0
    estimated_hours: int = 12
    is_free: bool = True
    price_label: str = "Miễn phí"
    accent_bg: str = "from-[#0B4B52] to-[#136F78]"


class InteractionRecord(BaseModel):
    student_id: str
    course_id: str
    progress_percent: float = 0.0
    watched_seconds: int = 0
    completed: bool = False
    rating: Optional[int] = None  # 1..5 explicit review rating


class RecommendedCourseDTO(BaseModel):
    courseId: str
    title: str
    category: str
    level: str
    levelLabel: str
    instructor: str
    thumbnailUrl: Optional[str] = None
    ratingAvg: float
    ratingCount: int
    enrolledCount: int
    estimatedHours: int
    isFree: bool
    priceLabel: str
    reason: str
    reasonType: Literal["CONTENT", "COLLABORATIVE", "HYBRID", "POPULAR", "EXPLORE"]
    matchScore: int
    accentBg: str
    skills: List[str] = Field(default_factory=list)


class RecommendationResponse(BaseModel):
    impressionId: str
    modelVersion: str
    strategy: str
    alphaWeight: float
    placement: str
    dataSource: str = "seed_fallback"
    generatedAt: datetime
    items: List[RecommendedCourseDTO]


class TelemetryEventRequest(BaseModel):
    impressionId: str
    studentId: Optional[str] = None
    courseId: str
    rankPosition: int = Field(ge=1)
    actionType: Literal["CLICK", "DISMISS", "ENROLL_ATTRIBUTED"]
    placement: Literal["DASHBOARD", "HOME", "COURSES", "COURSE_DETAIL", "POST_COMPLETION"] = "HOME"


class TelemetryEventResponse(BaseModel):
    status: str
    eventId: str
    recordedAt: datetime


class RetrainResponse(BaseModel):
    status: str
    modelVersion: str
    dataSource: str = "seed_fallback"
    artifactPath: str
    courseCount: int
    interactionCount: int
    offlineMetrics: dict
    trainedAt: datetime
