from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from .store import EventStore
from .tracker import IouTracker
from .types import HELMET, NO_HELMET, Detection, ViolationEvent
from .voting import HelmetVoter

RIDER_LABELS = ("person", "motorcycle")


def associate_helmet(
    riders: list[Detection], helmet_detections: list[Detection]
) -> list[Detection]:
    """Attach helmet readings to rider boxes, one reading per rider.

    A helmet or bare head sits in the upper part of a rider box. A reading
    is attached to a rider when the centre of the helmet box falls inside
    the rider box and above its vertical midpoint. Assignment is one to
    one: the most confident reading picks first, and it goes to the
    smallest rider box that contains it, which is usually the person
    rather than the larger motorcycle box around them. One bare head can
    therefore never vote on two tracks at once. The reading confidence is
    carried onto the rider as ``helmet_confidence`` so a confirmed event
    reports the helmet model confidence, not the rider detector score.
    Riders with no reading keep ``helmet=None`` instead of a guessed
    status.
    """
    readings = sorted(
        (d for d in helmet_detections if d.label in (HELMET, NO_HELMET)),
        key=lambda d: d.confidence,
        reverse=True,
    )
    assigned: dict[int, Detection] = {}
    for reading in readings:
        cx = (reading.bbox[0] + reading.bbox[2]) / 2
        cy = (reading.bbox[1] + reading.bbox[3]) / 2
        best_index = None
        best_area = None
        for index, rider in enumerate(riders):
            if index in assigned:
                continue
            x1, y1, x2, y2 = rider.bbox
            mid_y = y1 + (y2 - y1) / 2
            if x1 <= cx <= x2 and y1 <= cy <= mid_y:
                area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                if best_area is None or area < best_area:
                    best_index, best_area = index, area
        if best_index is not None:
            assigned[best_index] = reading
    result = []
    for index, rider in enumerate(riders):
        reading = assigned.get(index)
        if reading is None:
            result.append(rider)
        else:
            result.append(
                replace(
                    rider,
                    helmet=reading.label,
                    helmet_confidence=reading.confidence,
                )
            )
    return result


class Pipeline:
    """Frame by frame: track riders, vote on helmets, store violations.

    The pipeline takes detections, not pixels, so the logic can be tested
    with synthetic detections and the detector stays a replaceable part.
    Only person tracks vote. A motorcycle box is the vehicle, not the
    rider, and letting it vote too would record one bare head twice.
    """

    def __init__(
        self,
        store: EventStore,
        tracker: IouTracker | None = None,
        voter: HelmetVoter | None = None,
        fps: float = 25.0,
    ) -> None:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be a positive number")
        self.store = store
        self.tracker = tracker or IouTracker()
        self.voter = voter or HelmetVoter()
        self.fps = fps

    def process_frame(
        self,
        detections: list[Detection],
        frame_index: int,
        evidence_image=None,
        evidence_dir: str | Path | None = None,
    ) -> list[ViolationEvent]:
        if frame_index < 0:
            raise ValueError("frame_index must not be negative")
        riders = [d for d in detections if d.label in RIDER_LABELS]
        helmet_readings = [d for d in detections if d.label in (HELMET, NO_HELMET)]
        if helmet_readings:
            riders = associate_helmet(riders, helmet_readings)

        events = []
        for track, det in self.tracker.update(riders, frame_index):
            if det.label != "person":
                continue
            confidence = (
                det.helmet_confidence
                if det.helmet_confidence is not None
                else det.confidence
            )
            event = self.voter.observe(
                track_id=track.track_id,
                helmet_status=det.helmet,
                confidence=confidence,
                frame_index=frame_index,
                timestamp_s=frame_index / self.fps,
                bbox=det.bbox,
            )
            if event is not None:
                if evidence_image is not None and evidence_dir is not None:
                    evidence_path = self._save_evidence(
                        evidence_image, Path(evidence_dir), track.track_id,
                        frame_index, det.bbox,
                    )
                    if evidence_path is not None:
                        event = replace(event, evidence_path=evidence_path)
                event_id = self.store.add(event)
                events.append(replace(event, event_id=event_id))
        return events

    @staticmethod
    def _save_evidence(image, evidence_dir: Path, track_id: int,
                       frame_index: int, bbox) -> str | None:
        pad = 24
        left = max(0, int(bbox[0] - pad))
        upper = max(0, int(bbox[1] - pad))
        right = min(image.width, int(bbox[2] + pad))
        lower = min(image.height, int(bbox[3] + pad))
        if right <= left or lower <= upper:
            # Box fully outside the frame: record the event without a
            # crop instead of crashing on an empty image.
            return None
        evidence_dir.mkdir(parents=True, exist_ok=True)
        crop_path = evidence_dir / f"track-{track_id}-frame-{frame_index}.jpg"
        image.crop((left, upper, right, lower)).save(crop_path, quality=90)
        return str(crop_path)

    def process(
        self, frames: Iterable[list[Detection]]
    ) -> dict:
        frames_seen = 0
        detections_seen = 0
        events: list[ViolationEvent] = []
        track_ids: set[int] = set()
        for frame_index, detections in enumerate(frames):
            frames_seen += 1
            detections_seen += len(detections)
            events.extend(self.process_frame(detections, frame_index))
            track_ids.update(t.track_id for t in self.tracker.active_tracks)
        return {
            "frames_processed": frames_seen,
            "detections_seen": detections_seen,
            "tracks_seen": len(track_ids),
            "events_recorded": len(events),
            "events": events,
        }
