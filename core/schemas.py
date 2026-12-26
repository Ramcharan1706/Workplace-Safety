"""Typed vision and safety records. None means an unavailable/uncertain check."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

class RiskLevel(str, Enum):
    SAFE = "green"
    WARNING = "yellow"
    DANGER = "red"
    UNKNOWN = "gray"

@dataclass(slots=True)
class Detection:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]

@dataclass(slots=True)
class PersonAssessment:
    person_id: str
    person_box: tuple[int, int, int, int]
    person_confidence: float
    has_helmet: bool | None
    has_vest: bool | None
    nearest_machinery_distance: float | None  # image pixels, not physical distance
    rule_triggered: str
    reason: str
    status: str
    score: int | None
    risk_level: RiskLevel
    confidence_context: float
    near_machinery: bool | None = None
    helmet_confidence: float | None = None
    vest_confidence: float | None = None

@dataclass(slots=True)
class ViolationEvent:
    timestamp: datetime
    camera_id: str
    person_id: str
    severity: RiskLevel
    status: str
    rule_triggered: str
    reason: str
    score: int | None
    confidence: float

@dataclass(slots=True)
class FrameResult:
    camera_id: str
    timestamp: datetime
    frame_index: int
    fps: float
    detections: list[Detection] = field(default_factory=list)
    assessments: list[PersonAssessment] = field(default_factory=list)
    violations: list[ViolationEvent] = field(default_factory=list)
