from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    """Runtime settings, loaded from config.toml.

    Defaults match the demo. A real camera install would tune the counting
    line and zone to its own viewpoint instead of editing code.
    """

    confidence: float = 0.25
    voting_window: int = 9
    voting_min_votes: int = 5
    voting_threshold: float = 0.6
    counting_line_y: float = 0.72  # fraction of frame height
    zone_x: tuple[float, float] = (0.0, 1.0)  # fraction of frame width
    inference_every_n_frames: int = 3
    tile_grid: tuple[int, int] = (3, 2)  # columns, rows
    labels: tuple[str, ...] = field(default=("person", "motorcycle"))


def load_config(path: str | Path = "config.toml") -> Config:
    path = Path(path)
    if not path.exists():
        return Config()
    data = tomllib.loads(path.read_text())
    detector = data.get("detector", {})
    voting = data.get("voting", {})
    counting = data.get("counting", {})
    performance = data.get("performance", {})
    return Config(
        confidence=float(detector.get("confidence", Config.confidence)),
        voting_window=int(voting.get("window", Config.voting_window)),
        voting_min_votes=int(voting.get("min_votes", Config.voting_min_votes)),
        voting_threshold=float(voting.get("threshold", Config.voting_threshold)),
        counting_line_y=float(counting.get("line_y", Config.counting_line_y)),
        zone_x=tuple(counting.get("zone_x", Config.zone_x)),
        inference_every_n_frames=int(
            performance.get("inference_every_n_frames", Config.inference_every_n_frames)
        ),
        tile_grid=tuple(performance.get("tile_grid", Config.tile_grid)),
    )
