"""Build the demo video and screenshot from a real run.

Part 1 runs YOLO11n (ONNX, CPU) on a short sample traffic clip and tracks
people and motorcycles. The base COCO model has no helmet class, so this
part records zero violation events and says so on screen.

Part 2 is a clearly labelled synthetic scene that feeds helmet readings
through the same pipeline, proving the voting and one-event-per-rider
logic end to end into SQLite.

Usage:
    python scripts/run_demo.py [--seconds 8] [--fps 10]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from helmet_watch.config import load_config  # noqa: E402
from helmet_watch.counting import CountingLine  # noqa: E402
from helmet_watch.detector import OnnxYoloDetector  # noqa: E402
from helmet_watch.pipeline import Pipeline  # noqa: E402
from helmet_watch.store import EventStore  # noqa: E402
from helmet_watch.types import HELMET, NO_HELMET, Detection  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
COLORS = {"person": (45, 212, 191), "motorcycle": (251, 146, 60)}
W, H = 1280, 720


def font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT if bold else FONT_REGULAR, size)


def panel(draw: ImageDraw.ImageDraw, lines: list[str], caption: str) -> None:
    draw.rectangle([0, 0, W, 64], fill=(15, 23, 32))
    draw.text((18, 10), lines[0], font=font(26), fill=(255, 255, 255))
    draw.text((18, 40), lines[1], font=font(17, bold=False), fill=(180, 200, 215))
    draw.rectangle([0, H - 44, W, H], fill=(15, 23, 32))
    draw.text((18, H - 34), caption, font=font(18, bold=False), fill=(220, 230, 240))


def draw_boxes(draw, pairs) -> None:
    for track, det in pairs:
        color = COLORS.get(det.label, (255, 255, 255))
        x1, y1, x2, y2 = det.bbox
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"#{track.track_id} {det.label} {det.confidence:.2f}"
        tw = draw.textlength(label, font=font(16))
        ty = max(66, y1 - 22)
        draw.rectangle([x1, ty, x1 + tw + 8, ty + 21], fill=color)
        draw.text((x1 + 4, ty + 2), label, font=font(16), fill=(10, 15, 20))


def extract_frames(video: Path, out_dir: Path, seconds: int, fps: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-ss", "2", "-i", str(video),
            "-t", str(seconds), "-vf",
            f"fps={fps},scale={W}:{H}:flags=lanczos", "-q:v", "2",
            str(out_dir / "frame-%04d.jpg"),
        ],
        check=True,
    )
    return sorted(out_dir.glob("*.jpg"))


def stats_panel(draw, rows: list[tuple[str, str]]) -> None:
    x0, y0 = W - 300, 78
    draw.rectangle([x0, y0, W - 16, y0 + 30 + len(rows) * 26], fill=(15, 23, 32))
    draw.text((x0 + 14, y0 + 6), "LIVE STATS", font=font(17), fill=(148, 197, 255))
    for i, (name, value) in enumerate(rows):
        y = y0 + 34 + i * 26
        draw.text((x0 + 14, y), name, font=font(17, bold=False), fill=(200, 212, 224))
        tw = draw.textlength(value, font=font(17))
        draw.text((W - 30 - tw, y), value, font=font(17), fill=(255, 255, 255))


def run_real_clip(args, store: EventStore, frames_out: Path) -> dict:
    config = load_config(ROOT / "config.toml")
    frame_paths = extract_frames(
        ROOT / "data" / "sample-scooters.mp4", ROOT / "data" / "frames",
        args.seconds, args.fps,
    )
    detector = OnnxYoloDetector(
        ROOT / "models" / "yolo11n.onnx",
        confidence=config.confidence,
        labels={0: "person", 3: "motorcycle"},
    )
    pipeline = Pipeline(store, fps=float(args.fps))
    counting = CountingLine(config.counting_line_y, config.zone_x)
    unique_tracks: set[int] = set()
    per_label: dict[str, int] = {}
    trails: dict[int, list[tuple[float, float]]] = {}
    last_detections: list[Detection] = []
    inference_runs = 0
    best = (-1, None)
    started = time.perf_counter()

    for index, path in enumerate(frame_paths):
        image = Image.open(path).convert("RGB")
        if index % config.inference_every_n_frames == 0:
            last_detections = detector.detect_tiled(image, grid=config.tile_grid)
            inference_runs += 1
            for det in last_detections:
                per_label[det.label] = per_label.get(det.label, 0) + 1
        pairs = pipeline.tracker.update(last_detections, index)
        unique_tracks.update(t.track_id for t, _ in pairs)
        counting.update([t for t, _ in pairs], W, H)
        for track, _det in pairs:
            cx = (track.bbox[0] + track.bbox[2]) / 2
            cy = (track.bbox[1] + track.bbox[3]) / 2
            trail = trails.setdefault(track.track_id, [])
            trail.append((cx, cy))
            del trail[:-14]
        elapsed_so_far = time.perf_counter() - started
        draw = ImageDraw.Draw(image)
        line_y = config.counting_line_y * H
        draw.line([0, line_y, W, line_y], fill=(250, 204, 21), width=3)
        draw.text((16, line_y - 26), "counting line", font=font(17),
                  fill=(250, 204, 21))
        for track, det in pairs:
            trail = trails.get(track.track_id, [])
            if len(trail) > 1:
                draw.line(trail, fill=COLORS.get(det.label, (255, 255, 255)), width=2)
        draw_boxes(draw, pairs)
        panel(
            draw,
            [
                "helmet-watch: YOLO11n tiled detection and tracking",
                f"frame {index + 1}/{len(frame_paths)}   "
                f"in frame: {len(pairs)}   tracked so far: {len(unique_tracks)}",
            ],
            "Base COCO model has no helmet class, so this clip records no "
            "violation events. Helmet logic is shown next.",
        )
        stats_panel(
            draw,
            [
                ("motorcycles crossed", str(counting.total("motorcycle"))),
                ("people crossed", str(counting.total("person"))),
                ("no-helmet events", str(store.stats()["total_events"])),
                ("processing fps", f"{(index + 1) / elapsed_so_far:.1f}"),
            ],
        )
        out_path = frames_out / f"real-{index:04d}.jpg"
        image.save(out_path, quality=88)
        if len(pairs) > best[0]:
            best = (len(pairs), out_path)

    elapsed = time.perf_counter() - started
    if best[1] is not None:
        Image.open(best[1]).save(ROOT / "docs" / "screenshot.jpg", quality=90)
    return {
        "frames_processed": len(frame_paths),
        "inference_runs": inference_runs,
        "detections_by_label_on_inference_frames": per_label,
        "unique_tracks": len(unique_tracks),
        "crossings": counting.counts,
        "processing_fps": round(len(frame_paths) / elapsed, 2),
        "seconds": round(elapsed, 1),
    }


def run_synthetic(store: EventStore, frames_out: Path, fps: int) -> dict:
    """Two drawn riders, synthetic helmet readings, real pipeline code."""
    pipeline = Pipeline(store, fps=float(fps))
    total = 60
    event_frame = None
    for index in range(total):
        image = Image.new("RGB", (W, H), (32, 40, 48))
        draw = ImageDraw.Draw(image)
        draw.rectangle([0, 470, W, H - 44], fill=(52, 58, 64))
        for x in range(0, W, 120):
            draw.rectangle([x, 565, x + 64, 577], fill=(230, 230, 220))

        riders = []
        specs = [
            # x start, speed, lane y, helmet reading, name
            (60 + index * 13, 300, NO_HELMET, "rider A"),
            (140 + index * 11, 455, HELMET, "rider B"),
        ]
        for x, y, status, _name in specs:
            # Flicker on purpose: rider A reads as helmet on frame 3 only.
            reading = status
            if status == NO_HELMET and index == 3:
                reading = HELMET
            riders.append(
                Detection(
                    "person", 0.9, (x, y, x + 90, y + 170), helmet=reading
                )
            )
            draw.ellipse([x + 25, y, x + 65, y + 42], fill=(240, 200, 170))
            if status == HELMET:
                draw.pieslice([x + 20, y - 6, x + 70, y + 40], 180, 360,
                              fill=(59, 130, 246))
            draw.rectangle([x + 28, y + 44, x + 62, y + 110], fill=(90, 100, 115))
            draw.ellipse([x - 8, y + 128, x + 34, y + 170], outline=(200, 200, 200), width=6)
            draw.ellipse([x + 56, y + 128, x + 98, y + 170], outline=(200, 200, 200), width=6)
            draw.line([x + 13, y + 149, x + 45, y + 108, x + 77, y + 149],
                      fill=(200, 200, 200), width=6)

        events = pipeline.process_frame(
            riders, index,
            evidence_image=image,
            evidence_dir=ROOT / "data" / "evidence",
        )
        if events and event_frame is None:
            event_frame = index
        pairs = [
            (t, d) for t in pipeline.tracker.active_tracks
            for d in riders if d.bbox == t.bbox
        ]
        draw_boxes(draw, pairs)
        votes = pipeline.voter
        panel(
            draw,
            [
                "SYNTHETIC LOGIC TEST: voting and one event per rider",
                f"rider A votes: {votes.status(1)}   rider B votes: "
                f"{votes.status(2)}   events in database: "
                f"{store.stats()['total_events']}",
            ],
            "Synthetic detections, real pipeline. One flicker frame does "
            "not confirm, and rider A is recorded once, not per frame.",
        )
        if event_frame is not None and index - event_frame < 18:
            draw.rectangle([330, 92, 950, 150], fill=(185, 28, 28))
            draw.text(
                (352, 106),
                f"VIOLATION RECORDED: track 1, frame {event_frame}",
                font=font(28), fill=(255, 255, 255),
            )
        image.save(frames_out / f"synth-{index:04d}.jpg", quality=88)
    return {"frames": total, "event_frame": event_frame}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=8)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()

    frames_out = ROOT / "data" / "annotated"
    frames_out.mkdir(parents=True, exist_ok=True)
    for old in frames_out.glob("*.jpg"):
        old.unlink()
    db_path = ROOT / "data" / "events.db"
    if db_path.exists():
        db_path.unlink()
    store = EventStore(db_path)

    real = run_real_clip(args, store, frames_out)
    synthetic = run_synthetic(store, frames_out, args.fps)
    stats = {"real_clip": real, "synthetic": synthetic, "store": store.stats()}
    (ROOT / "demo").mkdir(exist_ok=True)
    (ROOT / "demo" / "stats.json").write_text(json.dumps(stats, indent=2))

    # Join both parts into one video.
    listing = ROOT / "data" / "annotated" / "list.txt"
    names = sorted(p.name for p in frames_out.glob("*.jpg"))
    listing.write_text("".join(f"file '{name}'\n" for name in names))
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
            "-r", str(args.fps), "-i", str(listing),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
            str(ROOT / "demo" / "helmet-watch-demo.mp4"),
        ],
        check=True,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
