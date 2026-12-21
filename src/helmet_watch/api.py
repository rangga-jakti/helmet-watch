from __future__ import annotations

import os

from fastapi import FastAPI, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .store import EventStore
from .types import ViolationEvent


class EventIn(BaseModel):
    track_id: int
    frame_index: int
    timestamp_s: float
    confidence: float = Field(ge=0.0, le=1.0)
    votes_no_helmet: int
    votes_total: int
    bbox: tuple[float, float, float, float]
    evidence_path: str | None = None


def create_app(db_path: str | None = None) -> FastAPI:
    store = EventStore(db_path or os.environ.get("HELMET_WATCH_DB", "data/events.db"))
    app = FastAPI(title="helmet-watch", version="0.1.0")
    app.state.store = store

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "events": store.stats()["total_events"]}

    @app.get("/events")
    def list_events(
        limit: int = Query(default=100, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> dict:
        events = store.list_events(limit=limit, offset=offset)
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
    def events_csv() -> PlainTextResponse:
        return PlainTextResponse(
            store.export_csv(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=events.csv"},
        )

    return app


app = create_app()
