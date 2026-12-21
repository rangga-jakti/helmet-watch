import pytest

from helmet_watch.types import HELMET, NO_HELMET
from helmet_watch.voting import HelmetVoter

BOX = (10.0, 10.0, 60.0, 120.0)


def feed(voter, track_id, statuses, start_frame=0):
    event = None
    for i, status in enumerate(statuses):
        result = voter.observe(
            track_id, status, 0.9, start_frame + i, (start_frame + i) / 25.0, BOX
        )
        if result is not None:
            event = result
    return event


def test_single_no_helmet_frame_is_not_a_violation():
    voter = HelmetVoter()
    assert feed(voter, 1, [NO_HELMET]) is None


def test_flicker_does_not_confirm():
    voter = HelmetVoter(window=9, min_votes=5, threshold=0.6)
    statuses = [NO_HELMET, HELMET, NO_HELMET, HELMET, NO_HELMET]
    assert feed(voter, 1, statuses) is None


def test_consistent_no_helmet_confirms_once():
    voter = HelmetVoter(window=9, min_votes=5, threshold=0.6)
    event = feed(voter, 7, [NO_HELMET] * 5)
    assert event is not None
    assert event.track_id == 7
    assert event.votes_no_helmet == 5
    assert event.votes_total == 5
    # Same rider, more frames: still one event.
    assert feed(voter, 7, [NO_HELMET] * 10, start_frame=5) is None


def test_majority_with_one_flicker_still_confirms():
    voter = HelmetVoter(window=9, min_votes=5, threshold=0.6)
    event = feed(voter, 3, [NO_HELMET, NO_HELMET, HELMET, NO_HELMET, NO_HELMET])
    assert event is not None
    assert event.votes_no_helmet == 4


def test_helmet_rider_never_confirms():
    voter = HelmetVoter()
    assert feed(voter, 2, [HELMET] * 20) is None
    assert voter.status(2) == HELMET


def test_unknown_observations_are_ignored():
    voter = HelmetVoter()
    assert feed(voter, 4, [None, None, None]) is None
    assert voter.status(4) == "unknown"


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        HelmetVoter(window=0)
    with pytest.raises(ValueError):
        HelmetVoter(window=5, min_votes=6)
    with pytest.raises(ValueError):
        HelmetVoter(threshold=0.5)
