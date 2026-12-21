from helmet_watch.config import load_config
from helmet_watch.counting import CountingLine
from helmet_watch.types import Track


def track(track_id, cy, label="motorcycle", cx=640.0):
    return Track(
        track_id=track_id,
        label=label,
        bbox=(cx - 30, cy - 60, cx + 30, cy + 60),
        confidence=0.9,
    )


def test_crossing_down_counted_once():
    line = CountingLine(line_y_fraction=0.5)
    for cy in (200.0, 300.0, 400.0, 380.0, 420.0, 500.0):
        line.update([track(1, cy)], 1280, 720)
    assert line.counts == {"motorcycle": {"down": 1, "up": 0}}


def test_crossing_up_and_labels_separate():
    line = CountingLine(line_y_fraction=0.5)
    line.update([track(1, 500.0), track(2, 200.0, label="person")], 1280, 720)
    line.update([track(1, 200.0), track(2, 500.0, label="person")], 1280, 720)
    assert line.counts["motorcycle"] == {"down": 0, "up": 1}
    assert line.counts["person"] == {"down": 1, "up": 0}
    assert line.total() == 2
    assert line.total("person") == 1


def test_zone_excludes_outside_tracks():
    line = CountingLine(line_y_fraction=0.5, zone_x_fraction=(0.25, 0.75))
    line.update([track(1, 200.0, cx=100.0)], 1280, 720)
    line.update([track(1, 500.0, cx=100.0)], 1280, 720)
    assert line.total() == 0


def test_config_defaults_when_missing(tmp_path):
    config = load_config(tmp_path / "nope.toml")
    assert config.confidence == 0.25
    assert config.inference_every_n_frames == 3


def test_config_reads_file(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        "[detector]\nconfidence = 0.4\n"
        "[voting]\nwindow = 11\nmin_votes = 7\nthreshold = 0.7\n"
        "[counting]\nline_y = 0.6\nzone_x = [0.1, 0.9]\n"
        "[performance]\ninference_every_n_frames = 2\ntile_grid = [2, 2]\n"
    )
    config = load_config(path)
    assert config.confidence == 0.4
    assert config.voting_window == 11
    assert config.counting_line_y == 0.6
    assert config.zone_x == (0.1, 0.9)
    assert config.tile_grid == (2, 2)
