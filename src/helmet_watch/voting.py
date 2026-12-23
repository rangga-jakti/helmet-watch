from __future__ import annotations

import math
from collections import deque

from .types import HELMET, NO_HELMET, UNKNOWN, BBox, ViolationEvent


class HelmetVoter:
    """Stable helmet decision per track, with one event per violator.

    A detector flickers: the same rider can read as helmet in one frame and
    no_helmet in the next. Recording a violation from a single frame would
    punish that flicker. Instead each track keeps a sliding window of its
    recent helmet observations, and a violation is emitted only when the
    window holds enough votes and no_helmet clearly wins the window.

    Once a track has produced an event it never produces another one, so a
    rider crossing the whole frame is still one row in the database.
    """

    def __init__(
        self,
        window: int = 9,
        min_votes: int = 5,
        threshold: float = 0.6,
    ) -> None:
        if window < 1:
            raise ValueError("window must be at least 1")
        if not 1 <= min_votes <= window:
            raise ValueError("min_votes must be between 1 and window")
        if not 0.5 < threshold <= 1.0:
            raise ValueError("threshold must be above 0.5 and at most 1.0")
        self.window = window
        self.min_votes = min_votes
        self.threshold = threshold
        self._votes: dict[int, deque[tuple[str, float]]] = {}
        self._emitted: set[int] = set()

    def observe(
        self,
        track_id: int,
        helmet_status: str | None,
        confidence: float,
        frame_index: int,
        timestamp_s: float,
        bbox: BBox,
        evidence_path: str | None = None,
    ) -> ViolationEvent | None:
        """Feed one observation. Returns an event the first time the track
        is confirmed as riding without a helmet, otherwise ``None``."""
        if helmet_status not in (HELMET, NO_HELMET):
            return None
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            return None
        votes = self._votes.setdefault(track_id, deque(maxlen=self.window))
        votes.append((helmet_status, confidence))

        if track_id in self._emitted or len(votes) < self.min_votes:
            return None
        no_helmet = [conf for status, conf in votes if status == NO_HELMET]
        # Strictly above the threshold: 3 of 5 at threshold 0.6 is a coin
        # flip pattern, not a confirmed violation.
        if len(no_helmet) / len(votes) <= self.threshold:
            return None

        self._emitted.add(track_id)
        return ViolationEvent(
            track_id=track_id,
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            confidence=sum(no_helmet) / len(no_helmet),
            votes_no_helmet=len(no_helmet),
            votes_total=len(votes),
            bbox=bbox,
            evidence_path=evidence_path,
        )

    def status(self, track_id: int) -> str:
        """Current majority reading for display, before any confirmation."""
        votes = self._votes.get(track_id)
        if not votes:
            return UNKNOWN
        no_helmet = sum(1 for status, _ in votes if status == NO_HELMET)
        if no_helmet * 2 > len(votes):
            return NO_HELMET
        if no_helmet * 2 < len(votes):
            return HELMET
        return UNKNOWN

    def forget(self, track_id: int) -> None:
        """Drop a finished track so long videos do not grow memory forever.
        The emitted set is kept on purpose: ids are never reused, and a
        forgotten violator must not be able to emit twice."""
        self._votes.pop(track_id, None)
