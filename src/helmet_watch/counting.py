from __future__ import annotations

from .types import Track


class CountingLine:
    """Count tracks crossing a horizontal line, per label and direction.

    A track is counted once per direction, so jitter on the line cannot
    inflate the numbers. Direction is named by screen movement: ``down``
    means the centroid moved from above the line to below it, which for a
    typical traffic camera is traffic approaching the camera.
    """

    def __init__(
        self,
        line_y_fraction: float = 0.72,
        zone_x_fraction: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        if not 0.0 <= line_y_fraction <= 1.0:
            raise ValueError("line_y_fraction must be between 0 and 1")
        if len(zone_x_fraction) != 2 or not (
            0.0 <= zone_x_fraction[0] < zone_x_fraction[1] <= 1.0
        ):
            raise ValueError("zone_x_fraction must be an increasing pair in 0..1")
        self.line_y_fraction = line_y_fraction
        self.zone_x_fraction = zone_x_fraction
        self._previous_y: dict[int, float] = {}
        self._counted: set[tuple[int, str]] = set()
        self.counts: dict[str, dict[str, int]] = {}

    def update(self, tracks: list[Track], frame_w: int, frame_h: int) -> None:
        if frame_w <= 0 or frame_h <= 0:
            raise ValueError("frame dimensions must be positive")
        line_y = self.line_y_fraction * frame_h
        zone_left = self.zone_x_fraction[0] * frame_w
        zone_right = self.zone_x_fraction[1] * frame_w
        for track in tracks:
            cx = (track.bbox[0] + track.bbox[2]) / 2
            cy = (track.bbox[1] + track.bbox[3]) / 2
            previous = self._previous_y.get(track.track_id)
            self._previous_y[track.track_id] = cy
            if previous is None or not (zone_left <= cx <= zone_right):
                continue
            direction = None
            if previous < line_y <= cy:
                direction = "down"
            elif previous > line_y >= cy:
                direction = "up"
            if direction is None:
                continue
            key = (track.track_id, direction)
            if key in self._counted:
                continue
            self._counted.add(key)
            per_label = self.counts.setdefault(track.label, {"down": 0, "up": 0})
            per_label[direction] += 1

    def total(self, label: str | None = None) -> int:
        if label is not None:
            per_label = self.counts.get(label, {})
            return per_label.get("down", 0) + per_label.get("up", 0)
        return sum(v["down"] + v["up"] for v in self.counts.values())

    def prune(self, live_track_ids: set[int]) -> None:
        """Forget positions of tracks that no longer exist.

        Counted keys are kept on purpose: ids are never reused, so a
        pruned track can never be counted twice if it somehow returns.
        """
        self._previous_y = {
            tid: y for tid, y in self._previous_y.items() if tid in live_track_ids
        }
