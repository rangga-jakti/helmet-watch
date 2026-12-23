from __future__ import annotations

from dataclasses import dataclass, field

# Bounding box in pixel coordinates: (x1, y1, x2, y2), top-left origin.
BBox = tuple[float, float, float, float]

HELMET = "helmet"
NO_HELMET = "no_helmet"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class Detection:
    """One object found in one frame.

    ``helmet`` is only meaningful for rider detections. It stays ``None``
    when the helmet stage has no opinion for this box, which is the honest
    state for a plain COCO model: COCO has person and motorcycle classes,
    but no helmet class.
    """

    label: str
    confidence: float
    bbox: BBox
    helmet: str | None = None
    helmet_confidence: float | None = None


@dataclass
class Track:
    track_id: int
    label: str
    bbox: BBox
    confidence: float
    hits: int = 1
    missed: int = 0
    first_frame: int = 0
    last_frame: int = 0


@dataclass(frozen=True)
class ViolationEvent:
    track_id: int
    frame_index: int
    timestamp_s: float
    confidence: float
    votes_no_helmet: int
    votes_total: int
    bbox: BBox
    evidence_path: str | None = None
    event_id: int | None = field(default=None, compare=False)
