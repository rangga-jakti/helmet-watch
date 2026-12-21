"""Measured before/after for the detection strategy.

Baseline: full-frame YOLO11n inference on every frame.
Optimised: tiled inference (3x2 overlapping tiles) every 3rd frame, with
the tracker carrying the last boxes on the frames in between.

Both run on the same extracted frames, same machine, back to back. The
point is the trade: tiling finds far more small riders, frame skipping
pays for it.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image  # noqa: E402

from helmet_watch.detector import OnnxYoloDetector  # noqa: E402
from helmet_watch.tracker import IouTracker  # noqa: E402


def main() -> None:
    frame_paths = sorted((ROOT / "data" / "frames").glob("*.jpg"))[:60]
    if not frame_paths:
        raise SystemExit("no frames found, run scripts/run_demo.py first")
    images = [Image.open(p).convert("RGB") for p in frame_paths]
    detector = OnnxYoloDetector(
        ROOT / "models" / "yolo11n.onnx",
        confidence=0.25,
        labels={0: "person", 3: "motorcycle"},
    )
    # Warm up the ONNX session so model loading is not timed.
    detector.detect(images[0])

    started = time.perf_counter()
    baseline_dets = 0
    for image in images:
        baseline_dets += len(detector.detect(image))
    baseline_s = time.perf_counter() - started

    tracker = IouTracker()
    last_detections = []
    optimised_dets = 0
    inference_runs = 0
    started = time.perf_counter()
    for index, image in enumerate(images):
        if index % 3 == 0:
            last_detections = detector.detect_tiled(image, grid=(3, 2))
            inference_runs += 1
        optimised_dets += len(last_detections)
        tracker.update(last_detections, index)
    optimised_s = time.perf_counter() - started

    result = {
        "frames": len(images),
        "baseline_full_frame_every_frame": {
            "seconds": round(baseline_s, 2),
            "fps": round(len(images) / baseline_s, 2),
            "avg_detections_per_frame": round(baseline_dets / len(images), 1),
        },
        "optimised_tiled_every_3rd_frame": {
            "seconds": round(optimised_s, 2),
            "fps": round(len(images) / optimised_s, 2),
            "inference_runs": inference_runs,
            "avg_detections_per_frame": round(optimised_dets / len(images), 1),
        },
    }
    (ROOT / "demo").mkdir(exist_ok=True)
    (ROOT / "demo" / "benchmark.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
