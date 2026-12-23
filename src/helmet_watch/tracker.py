from __future__ import annotations

from .types import BBox, Detection, Track


def iou(a: BBox, b: BBox) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class IouTracker:
    """Small greedy IoU tracker.

    This is deliberately not called ByteTrack. ByteTrack through
    ultralytics needs the torch stack, which is heavy for this machine.
    For a fixed traffic camera at a reasonable frame rate, matching boxes
    by overlap from one frame to the next keeps ids stable enough to prove
    the rest of the system, and the interface here is the same one a real
    ByteTrack adapter would expose later.

    Matching runs in two passes, high confidence detections first, then the
    leftovers. That borrows ByteTrack's main idea (do not throw low
    confidence boxes away) without pretending to be ByteTrack.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        high_confidence: float = 0.5,
        max_missed: int = 15,
    ) -> None:
        if not 0.0 <= iou_threshold < 1.0:
            raise ValueError("iou_threshold must be in [0, 1)")
        if not 0.0 <= high_confidence <= 1.0:
            raise ValueError("high_confidence must be between 0 and 1")
        if max_missed < 0:
            raise ValueError("max_missed must not be negative")
        self.iou_threshold = iou_threshold
        self.high_confidence = high_confidence
        self.max_missed = max_missed
        self._tracks: dict[int, Track] = {}
        self._next_id = 1

    @property
    def active_tracks(self) -> list[Track]:
        return sorted(self._tracks.values(), key=lambda t: t.track_id)

    def _match_pass(
        self,
        pool: list[Detection],
        unmatched_tracks: dict[int, Track],
        frame_index: int,
        matched: list[tuple[Track, Detection]],
    ) -> list[Detection]:
        """Greedily match one pool. Returns detections that found no track."""
        leftovers = []
        for det in pool:
            best_id, best_score = None, self.iou_threshold
            for track_id, track in unmatched_tracks.items():
                if track.label != det.label:
                    continue
                score = iou(track.bbox, det.bbox)
                if score > best_score:
                    best_id, best_score = track_id, score
            if best_id is None:
                leftovers.append(det)
                continue
            track = unmatched_tracks.pop(best_id)
            track.bbox = det.bbox
            track.confidence = det.confidence
            track.hits += 1
            track.missed = 0
            track.last_frame = frame_index
            matched.append((track, det))
        return leftovers

    def update(
        self, detections: list[Detection], frame_index: int
    ) -> list[tuple[Track, Detection]]:
        """Match detections to tracks. Returns the pairs that are alive in
        this frame, creating tracks for unmatched detections."""
        matched: list[tuple[Track, Detection]] = []
        unmatched_tracks = dict(self._tracks)

        high = [d for d in detections if d.confidence >= self.high_confidence]
        low = [d for d in detections if d.confidence < self.high_confidence]
        leftovers = self._match_pass(high, unmatched_tracks, frame_index, matched)
        leftovers += self._match_pass(low, unmatched_tracks, frame_index, matched)

        for det in leftovers:
            track = Track(
                track_id=self._next_id,
                label=det.label,
                bbox=det.bbox,
                confidence=det.confidence,
                first_frame=frame_index,
                last_frame=frame_index,
            )
            self._next_id += 1
            self._tracks[track.track_id] = track
            matched.append((track, det))

        for track_id, track in list(unmatched_tracks.items()):
            track.missed += 1
            if track.missed > self.max_missed:
                del self._tracks[track_id]

        return matched
