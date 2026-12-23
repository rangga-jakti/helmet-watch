from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


def _pair(value, name: str) -> tuple:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__"):
        raise ValueError(f"{name} must be a pair")
    items = tuple(value)
    if len(items) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    return items


@dataclass
class Config:
    """Runtime settings, loaded from config.toml.

    Defaults match the demo. A real camera install would tune the counting
    line and zone to its own viewpoint instead of editing code. Every value
    is range checked here so a typo in config.toml fails at startup with a
    clear message instead of quietly changing detection behaviour.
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

    def __post_init__(self) -> None:
        if not math.isfinite(self.confidence) or not 0.0 < self.confidence <= 1.0:
            raise ValueError("confidence must be above 0 and at most 1")
        if self.voting_window < 1:
            raise ValueError("voting_window must be at least 1")
        if not 1 <= self.voting_min_votes <= self.voting_window:
            raise ValueError("voting_min_votes must be between 1 and voting_window")
        if not math.isfinite(self.voting_threshold) or not 0.5 < self.voting_threshold <= 1.0:
            raise ValueError("voting_threshold must be above 0.5 and at most 1")
        if not math.isfinite(self.counting_line_y) or not 0.0 <= self.counting_line_y <= 1.0:
            raise ValueError("counting_line_y must be between 0 and 1")
        zone = _pair(self.zone_x, "zone_x")
        zone = (float(zone[0]), float(zone[1]))
        if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in zone) or zone[0] >= zone[1]:
            raise ValueError("zone_x must be an increasing pair between 0 and 1")
        self.zone_x = zone
        if self.inference_every_n_frames < 1:
            raise ValueError("inference_every_n_frames must be at least 1")
        grid = _pair(self.tile_grid, "tile_grid")
        grid = (int(grid[0]), int(grid[1]))
        if not 1 <= grid[0] <= 8 or not 1 <= grid[1] <= 8:
            raise ValueError("tile_grid values must be between 1 and 8")
        self.tile_grid = grid
        if not self.labels or not all(
            isinstance(label, str) and label for label in self.labels
        ):
            raise ValueError("labels must contain non-empty strings")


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
        zone_x=counting.get("zone_x", Config.zone_x),
        inference_every_n_frames=int(
            performance.get("inference_every_n_frames", Config.inference_every_n_frames)
        ),
        tile_grid=performance.get("tile_grid", Config.tile_grid),
    )
