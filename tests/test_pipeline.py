from helmet_watch.pipeline import Pipeline, associate_helmet
from helmet_watch.store import EventStore
from helmet_watch.types import HELMET, NO_HELMET, Detection


def rider(x, helmet=None, conf=0.9):
    return Detection("person", conf, (x, 100.0, x + 70.0, 260.0), helmet=helmet)


def test_associate_helmet_by_position():
    riders = [rider(100.0), rider(400.0)]
    readings = [
        Detection(HELMET, 0.8, (120.0, 110.0, 150.0, 140.0)),
        Detection(NO_HELMET, 0.85, (420.0, 110.0, 450.0, 140.0)),
    ]
    result = associate_helmet(riders, readings)
    assert [r.helmet for r in result] == [HELMET, NO_HELMET]


def test_associate_helmet_ignores_low_readings():
    riders = [rider(100.0)]
    readings = [Detection(NO_HELMET, 0.9, (120.0, 220.0, 150.0, 250.0))]
    assert associate_helmet(riders, readings)[0].helmet is None


def test_pipeline_records_one_event_per_violator():
    store = EventStore(":memory:")
    pipeline = Pipeline(store, fps=25.0)
    frames = []
    for i in range(30):
        frames.append(
            [
                rider(100.0 + i * 4, helmet=NO_HELMET),
                rider(500.0 - i * 2, helmet=HELMET),
            ]
        )
    result = pipeline.process(frames)
    assert result["frames_processed"] == 30
    assert result["tracks_seen"] == 2
    assert result["events_recorded"] == 1
    assert store.stats()["total_events"] == 1


def test_pipeline_without_helmet_model_records_nothing():
    # Plain COCO detections carry no helmet reading. The honest outcome is
    # tracked riders and zero violation events, never invented ones.
    store = EventStore(":memory:")
    pipeline = Pipeline(store)
    frames = [[rider(100.0 + i * 4)] for i in range(30)]
    result = pipeline.process(frames)
    assert result["tracks_seen"] == 1
    assert result["events_recorded"] == 0
