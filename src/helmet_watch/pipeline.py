from __future__ import annotations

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
    """Attach helmet readings to rider boxes.

    A helmet or bare head sits in the upper part of a rider box. A reading
    is attached to a rider when the centre of the helmet box falls inside
    the rider box and above its vertical midpoint. If several readings land
    on the same rider, the most confident one wins. Riders with no reading
    keep ``helmet=None`` instead of a guessed status.
    """
    readings = [d for d in helmet_detections if d.label in (HELMET, NO_HELMET)]
    result = []
    for rider in riders:
        x1, y1, x2, y2 = rider.bbox
        mid_y = y1 + (y2 - y1) / 2
        best: Detection | None = None
        for reading in readings:
            cx = (reading.bbox[0] + reading.bbox[2]) / 2
            cy = (reading.bbox[1] + reading.bbox[3]) / 2
            if x1 <= cx <= x2 and y1 <= cy <= mid_y:
                if best is None or reading.confidence > best.confidence:
                    best = reading
        if best is None:
            result.append(rider)
        else:
            result.append(replace(rider, helmet=best.label))
    return result


class Pipeline:
    """Frame by frame: track riders, vote on helmets, store violations.

    The pipeline takes detections, not pixels, so the logic can be tested
    with synthetic detections and the detector stays a replaceable part.
    """

    def __init__(
        self,
        store: EventStore,
        tracker: IouTracker | None = None,
        voter: HelmetVoter | None = None,
        fps: float = 25.0,
    ) -> None:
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
        riders = [d for d in detections if d.label in RIDER_LABELS]
        helmet_readings = [d for d in detections if d.label in (HELMET, NO_HELMET)]
        if helmet_readings:
            riders = associate_helmet(riders, helmet_readings)

        events = []
        for track, det in self.tracker.update(riders, frame_index):
            event = self.voter.observe(
                track_id=track.track_id,
                helmet_status=det.helmet,
                confidence=det.confidence,
                frame_index=frame_index,
                timestamp_s=frame_index / self.fps,
                bbox=det.bbox,
            )
            if event is not None:
                if evidence_image is not None and evidence_dir is not None:
                    evidence_dir = Path(evidence_dir)
                    evidence_dir.mkdir(parents=True, exist_ok=True)
                    crop_path = evidence_dir / f"track-{track.track_id}.jpg"
                    x1, y1, x2, y2 = det.bbox
                    pad = 24
                    crop = evidence_image.crop(
                        (
                            max(0, int(x1 - pad)),
                            max(0, int(y1 - pad)),
                            min(evidence_image.width, int(x2 + pad)),
                            min(evidence_image.height, int(y2 + pad)),
                        )
                    )
                    crop.save(crop_path, quality=90)
                    event = replace(event, evidence_path=str(crop_path))
                event_id = self.store.add(event)
                events.append(replace(event, event_id=event_id))
        return events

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
