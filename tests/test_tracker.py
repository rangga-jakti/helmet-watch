from helmet_watch.tracker import IouTracker, iou
from helmet_watch.types import Detection


def det(x, label="motorcycle", conf=0.9):
    return Detection(label, conf, (x, 100.0, x + 80.0, 220.0))


def test_iou_identical_boxes():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_iou_disjoint_boxes():
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_moving_rider_keeps_id():
    tracker = IouTracker()
    ids = []
    for frame in range(10):
        pairs = tracker.update([det(100.0 + frame * 6)], frame)
        ids.append(pairs[0][0].track_id)
    assert len(set(ids)) == 1


def test_two_riders_get_different_ids():
    tracker = IouTracker()
    pairs = tracker.update([det(0.0), det(300.0)], 0)
    assert len({t.track_id for t, _ in pairs}) == 2
    pairs = tracker.update([det(8.0), det(292.0)], 1)
    assert len({t.track_id for t, _ in pairs}) == 2


def test_low_confidence_detection_still_matches():
    tracker = IouTracker()
    first = tracker.update([det(100.0, conf=0.9)], 0)[0][0].track_id
    second = tracker.update([det(106.0, conf=0.3)], 1)[0][0].track_id
    assert first == second


def test_track_expires_after_max_missed():
    tracker = IouTracker(max_missed=3)
    tracker.update([det(100.0)], 0)
    for frame in range(1, 6):
        tracker.update([], frame)
    assert tracker.active_tracks == []
    # A rider appearing later is a new id, never a recycled one.
    pairs = tracker.update([det(100.0)], 6)
    assert pairs[0][0].track_id == 2


def test_different_labels_do_not_match():
    tracker = IouTracker()
    tracker.update([det(100.0, label="person")], 0)
    pairs = tracker.update([det(100.0, label="motorcycle")], 1)
    assert pairs[0][0].track_id == 2
