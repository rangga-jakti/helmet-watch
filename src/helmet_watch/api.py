from __future__ import annotations

import math
import os
from pathlib import PurePosixPath, PureWindowsPath

from fastapi import FastAPI, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from .store import EventStore
from .types import ViolationEvent


class EventIn(BaseModel):
    track_id: int = Field(ge=1)
    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)
    votes_no_helmet: int = Field(ge=0)
    votes_total: int = Field(ge=1)
    bbox: tuple[float, float, float, float]
    evidence_path: str | None = Field(default=None, max_length=512)

    @field_validator("timestamp_s", "confidence")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("value must be finite")
        return value

    @field_validator("evidence_path")
    @classmethod
    def _relative_evidence_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        # Evidence paths are stored and shown on the dashboard. Accept
        # only plain relative paths so a posted event cannot leak or
        # point at absolute filesystem locations.
        if (
            PurePosixPath(value).is_absolute()
            or PureWindowsPath(value).is_absolute()
            or ".." in PurePosixPath(value).parts
            or ".." in PureWindowsPath(value).parts
        ):
            raise ValueError("evidence_path must be a relative path")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> "EventIn":
        if self.votes_no_helmet > self.votes_total:
            raise ValueError("votes_no_helmet cannot exceed votes_total")
        x1, y1, x2, y2 = self.bbox
        if not all(math.isfinite(v) for v in self.bbox) or x2 <= x1 or y2 <= y1:
            raise ValueError("bbox must be finite with x2 > x1 and y2 > y1")
        return self


def create_app(db_path: str | None = None) -> FastAPI:
    store = EventStore(db_path or os.environ.get("HELMET_WATCH_DB", "data/events.db"))
    app = FastAPI(title="helmet-watch", version="0.2.0")
    app.state.store = store

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "events": store.stats()["total_events"]}

    @app.get("/events")
    def list_events(
        limit: int = Query(default=100, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
        min_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
        since_s: float | None = Query(default=None, ge=0.0),
        until_s: float | None = Query(default=None, ge=0.0),
    ) -> dict:
        events = store.list_events(
            limit=limit,
            offset=offset,
            min_confidence=min_confidence,
            since_s=since_s,
            until_s=until_s,
        )
        return {"count": len(events), "events": events}

    @app.post("/events", status_code=201)
    def create_event(payload: EventIn) -> dict:
        event_id = store.add(
            ViolationEvent(
                track_id=payload.track_id,
                frame_index=payload.frame_index,
                timestamp_s=payload.timestamp_s,
                confidence=payload.confidence,
                votes_no_helmet=payload.votes_no_helmet,
                votes_total=payload.votes_total,
                bbox=payload.bbox,
                evidence_path=payload.evidence_path,
            )
        )
        return {"id": event_id}

    @app.get("/stats")
    def stats() -> dict:
        return store.stats()

    @app.get("/events.csv", response_class=PlainTextResponse)
    def events_csv(
        min_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
        since_s: float | None = Query(default=None, ge=0.0),
        until_s: float | None = Query(default=None, ge=0.0),
    ) -> PlainTextResponse:
        return PlainTextResponse(
            store.export_csv(
                min_confidence=min_confidence, since_s=since_s, until_s=until_s
            ),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=events.csv"},
        )

    return app


app = create_app()
