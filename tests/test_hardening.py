import pytest
from fastapi.testclient import TestClient
from PIL import Image

from helmet_watch.api import create_app
from helmet_watch.config import Config, load_config
from helmet_watch.counting import CountingLine
from helmet_watch.pipeline import Pipeline, associate_helmet
from helmet_watch.store import EventStore
from helmet_watch.tracker import IouTracker, iou
from helmet_watch.types import NO_HELMET, Detection, Track, ViolationEvent
from helmet_watch.voting import HelmetVoter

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


def test_one_reading_never_votes_on_two_riders():
    person = Detection("person", 0.9, (100.0, 100.0, 170.0, 260.0))
    motorcycle = Detection("motorcycle", 0.9, (60.0, 90.0, 260.0, 300.0))
    reading = Detection(NO_HELMET, 0.8, (120.0, 110.0, 150.0, 140.0))
    result = associate_helmet([person, motorcycle], [reading])
    labelled = [r for r in result if r.helmet == NO_HELMET]
    assert len(labelled) == 1
    assert labelled[0].label == "person"
    assert labelled[0].helmet_confidence == 0.8


def test_motorcycle_track_alone_records_no_event():
    store = EventStore(":memory:")
    pipeline = Pipeline(store)
    frames = [
        [Detection("motorcycle", 0.9, (100.0, 100.0, 300.0, 300.0), helmet=NO_HELMET)]
        for _ in range(10)
    ]
    assert pipeline.process(frames)["events_recorded"] == 0


def test_event_confidence_comes_from_helmet_reading():
    store = EventStore(":memory:")
    pipeline = Pipeline(store)
    frames = []
    for i in range(6):
        frames.append(
            [
                Detection("person", 0.99, (100.0 + i, 100.0, 170.0 + i, 260.0)),
                Detection(NO_HELMET, 0.7, (120.0 + i, 110.0, 150.0 + i, 140.0)),
            ]
        )
    result = pipeline.process(frames)
    assert result["events_recorded"] == 1
    assert result["events"][0].confidence == pytest.approx(0.7)


def test_pipeline_rejects_bad_fps_and_frame_index():
    with pytest.raises(ValueError):
        Pipeline(EventStore(":memory:"), fps=0)
    pipeline = Pipeline(EventStore(":memory:"))
    with pytest.raises(ValueError):
        pipeline.process_frame([], -1)


def test_evidence_crop_outside_frame_does_not_crash(tmp_path):
    store = EventStore(":memory:")
    pipeline = Pipeline(store)
    image = Image.new("RGB", (100, 100))
    rider = Detection(
        "person", 0.9, (500.0, 500.0, 560.0, 660.0), helmet=NO_HELMET
    )
    events = []
    for frame in range(6):
        events.extend(
            pipeline.process_frame(
                [rider], frame, evidence_image=image, evidence_dir=tmp_path
            )
        )
    assert len(events) == 1
    assert events[0].evidence_path is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"confidence": 0},
        {"confidence": 1.5},
        {"voting_threshold": 0.5},
        {"counting_line_y": 1.2},
        {"zone_x": (0.9, 0.1)},
        {"zone_x": (0.1,)},
        {"inference_every_n_frames": 0},
        {"tile_grid": (0, 2)},
        {"tile_grid": (3, 2, 1)},
    ],
)
def test_config_rejects_out_of_range_values(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_config_file_with_bad_value_fails_loudly(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[detector]\nconfidence = 2.0\n")
    with pytest.raises(ValueError):
        load_config(path)


def test_counting_and_tracker_reject_bad_parameters():
    with pytest.raises(ValueError):
        CountingLine(line_y_fraction=1.5)
    with pytest.raises(ValueError):
        CountingLine(zone_x_fraction=(0.8, 0.2))
    with pytest.raises(ValueError):
        IouTracker(iou_threshold=1.0)
    with pytest.raises(ValueError):
        IouTracker(max_missed=-1)
    assert iou((10, 10, 0, 0), (0, 0, 10, 10)) == 0.0


def test_counting_prune_forgets_dead_tracks():
    line = CountingLine(line_y_fraction=0.5)
    track = Track(1, "person", (600.0, 100.0, 660.0, 220.0), 0.9)
    line.update([track], 1280, 720)
    line.prune(set())
    assert line._previous_y == {}


def test_voter_ignores_impossible_confidence():
    voter = HelmetVoter()
    for frame in range(6):
        assert voter.observe(1, NO_HELMET, 1.5, frame, frame / 25.0,
                             (0.0, 0.0, 10.0, 10.0)) is None
    assert voter.status(1) == "unknown"


def test_store_rejects_unbounded_listing_and_escapes_csv():
    store = EventStore(":memory:")
    with pytest.raises(ValueError):
        store.list_events(limit=-1)
    with pytest.raises(ValueError):
        store.list_events(offset=-1)
    store.add(
        ViolationEvent(1, 0, 0.0, 0.9, 5, 5, (0.0, 0.0, 10.0, 10.0),
                       evidence_path="=cmd|' /C calc'!A0")
    )
    assert "'=cmd" in store.export_csv()


def test_api_rejects_inconsistent_events(tmp_path):
    api = TestClient(create_app(str(tmp_path / "events.db")))
    for bad in (
        dict(EVENT, votes_no_helmet=10),
        dict(EVENT, track_id=0),
        dict(EVENT, timestamp_s=-1.0),
        dict(EVENT, bbox=[90.0, 20.0, 10.0, 200.0]),
        dict(EVENT, evidence_path="/etc/passwd"),
        dict(EVENT, evidence_path="../secret.jpg"),
    ):
        assert api.post("/events", json=bad).status_code == 422


def test_api_event_filters(tmp_path):
    api = TestClient(create_app(str(tmp_path / "events.db")))
    api.post("/events", json=EVENT)
    api.post("/events", json=dict(EVENT, track_id=4, timestamp_s=3700.0,
                                   confidence=0.4))
    assert api.get("/events", params={"min_confidence": 0.5}).json()["count"] == 1
    assert api.get("/events", params={"since_s": 100}).json()["count"] == 1
    assert api.get("/events", params={"until_s": 100}).json()["count"] == 1
    csv_text = api.get("/events.csv", params={"min_confidence": 0.5}).text
    assert len(csv_text.strip().splitlines()) == 2
