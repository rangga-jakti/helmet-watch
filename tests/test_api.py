from fastapi.testclient import TestClient

from helmet_watch.api import create_app

EVENT = {
    "track_id": 3,
    "frame_index": 120,
    "timestamp_s": 4.8,
    "confidence": 0.87,
    "votes_no_helmet": 7,
    "votes_total": 9,
    "bbox": [10.0, 20.0, 90.0, 200.0],
    "evidence_path": "data/evidence/track-3.jpg",
}


def client(tmp_path):
    return TestClient(create_app(str(tmp_path / "events.db")))


def test_health(tmp_path):
    response = client(tmp_path).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "events": 0}


def test_create_list_and_stats(tmp_path):
    api = client(tmp_path)
    assert api.post("/events", json=EVENT).status_code == 201
    second = dict(EVENT, track_id=4, timestamp_s=3700.0)
    assert api.post("/events", json=second).status_code == 201

    listing = api.get("/events").json()
    assert listing["count"] == 2
    assert listing["events"][0]["track_id"] == 3

    stats = api.get("/stats").json()
    assert stats["total_events"] == 2
    assert stats["events_per_hour"] == [
        {"hour": 0, "count": 1},
        {"hour": 1, "count": 1},
    ]


def test_csv_export(tmp_path):
    api = client(tmp_path)
    api.post("/events", json=EVENT)
    response = api.get("/events.csv")
    assert response.status_code == 200
    lines = response.text.strip().splitlines()
    assert lines[0].startswith("id,track_id,frame_index")
    assert len(lines) == 2
    assert ",3,120,4.8," in lines[1]


def test_invalid_confidence_rejected(tmp_path):
    api = client(tmp_path)
    bad = dict(EVENT, confidence=1.5)
    assert api.post("/events", json=bad).status_code == 422
