"""Kaggle CPU batch run for helmet-watch.

Downloads the licensed sample clip and a public helmet detector, runs
detection, tracking, voting, counting and annotation, benchmarks the
baseline against the optimised strategy, and writes outputs to
/kaggle/working.

Sample video: "Scooters and Cars on Street" by Dimas Prasetya on Pexels
(free license), https://www.pexels.com/video/scooters-and-cars-on-street-14552310/
Helmet weights: Samarjitkashyp/helmet-detection on GitHub (MIT code;
weights derived from Ultralytics YOLOv8 under AGPL-3.0, datasets CC BY 4.0
and MIT, per the project page).
"""

import json
import subprocess
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path

WORK = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "ultralytics"],
    check=True,
)

VIDEO_URL = (
    "https://videos.pexels.com/video-files/14552310/"
    "14552310-hd_1920_1080_50fps.mp4"
)
HELMET_URL = (
    "https://raw.githubusercontent.com/Samarjitkashyp/helmet-detection/"
    "main/backend/models/best.pt"
)

for url, name in ((VIDEO_URL, "sample-scooters.mp4"), (HELMET_URL, "helmet-best.pt")):
    target = WORK / name
    if not target.exists():
        print("downloading", name, flush=True)
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
                ),
                "Referer": "https://www.pexels.com/",
            },
        )
        with urllib.request.urlopen(request) as response, open(target, "wb") as fh:
            fh.write(response.read())
    print(name, target.stat().st_size)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402

W, H, FPS = 1280, 720, 10
cap = cv2.VideoCapture(str(WORK / "sample-scooters.mp4"))
source_fps = cap.get(cv2.CAP_PROP_FPS) or 50
frames = []
index = 0
while len(frames) < 80:
    ok, frame = cap.read()
    if not ok:
        break
    t = index / source_fps
    index += 1
    if t < 2.0:
        continue
    if len(frames) == 0 or t >= 2.0 + len(frames) / FPS:
        frames.append(cv2.resize(frame, (W, H)))
cap.release()
print("frames", len(frames), "source fps", source_fps)

coco = YOLO("yolo11n.pt")
helmet_model = YOLO(str(WORK / "helmet-best.pt"))
print("helmet classes", helmet_model.names)
print("coco classes of interest", {k: coco.names[k] for k in (0, 3)})


def run_model(model, image, conf=0.25, classes=None):
    result = model.predict(
        image, imgsz=640, conf=conf, classes=classes, verbose=False
    )[0]
    out = []
    for box in result.boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        out.append(
            {
                "label": model.names[int(box.cls[0])],
                "conf": float(box.conf[0]),
                "bbox": (x1, y1, x2, y2),
            }
        )
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def nms(dets, threshold=0.45):
    kept = []
    for det in sorted(dets, key=lambda d: d["conf"], reverse=True):
        if any(
            det["label"] == k["label"] and iou(det["bbox"], k["bbox"]) > threshold
            for k in kept
        ):
            continue
        kept.append(det)
    return kept


def helmet_tiled(image, grid=(3, 2), overlap=0.25):
    cols, rows = grid
    tile_w, tile_h = W / cols, H / rows
    pad_x, pad_y = tile_w * overlap / 2, tile_h * overlap / 2
    merged = []
    for row in range(rows):
        for col in range(cols):
            x0 = max(0, int(col * tile_w - pad_x))
            y0 = max(0, int(row * tile_h - pad_y))
            x1 = min(W, int((col + 1) * tile_w + pad_x))
            y1 = min(H, int((row + 1) * tile_h + pad_y))
            for det in run_model(helmet_model, image[y0:y1, x0:x1]):
                bx1, by1, bx2, by2 = det["bbox"]
                merged.append(
                    {
                        "label": det["label"],
                        "conf": det["conf"],
                        "bbox": (bx1 + x0, by1 + y0, bx2 + x0, by2 + y0),
                    }
                )
    return nms(merged)


def normalise_helmet_label(label):
    label = label.lower().replace("-", "_").replace(" ", "_")
    if "no" in label or "without" in label:
        return "no_helmet"
    return "helmet"


# Benchmark on the first 30 frames: baseline full-frame both models every
# frame, optimised tiled helmet every 3rd frame with reuse in between.
bench_frames = frames[:30]
run_model(coco, bench_frames[0], classes=[0, 3])
run_model(helmet_model, bench_frames[0])

started = time.perf_counter()
baseline_dets = 0
for image in bench_frames:
    baseline_dets += len(run_model(coco, image, classes=[0, 3]))
    baseline_dets += len(run_model(helmet_model, image))
baseline_s = time.perf_counter() - started

started = time.perf_counter()
optimised_dets = 0
last = []
for i, image in enumerate(bench_frames):
    if i % 3 == 0:
        last = run_model(coco, image, classes=[0, 3]) + helmet_tiled(image)
    optimised_dets += len(last)
optimised_s = time.perf_counter() - started

benchmark = {
    "machine": "Kaggle CPU",
    "frames": len(bench_frames),
    "baseline_full_frame_every_frame": {
        "seconds": round(baseline_s, 2),
        "fps": round(len(bench_frames) / baseline_s, 2),
        "avg_detections_per_frame": round(baseline_dets / len(bench_frames), 1),
    },
    "optimised_tiled_helmet_every_3rd_frame": {
        "seconds": round(optimised_s, 2),
        "fps": round(len(bench_frames) / optimised_s, 2),
        "avg_detections_per_frame": round(optimised_dets / len(bench_frames), 1),
    },
}
print("benchmark", json.dumps(benchmark))

# Main run with the optimised strategy. Head readings are tracked directly:
# a helmet or bare head box is the rider unit for voting.
tracks = {}
next_id = 1
votes = {}
emitted = set()
events = []
trails = {}
crossed = {"down": 0, "up": 0}
counted = set()
previous_y = {}
line_y = int(0.72 * H)
last_coco, last_helmet = [], []
unique_tracks = set()
label_counts = {}
best = (-1, None)
writer = cv2.VideoWriter(
    str(WORK / "helmet-watch-kaggle.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    FPS,
    (W, H),
)
started = time.perf_counter()

for index, image in enumerate(frames):
    if index % 3 == 0:
        last_coco = run_model(coco, image, classes=[0, 3])
        last_helmet = helmet_tiled(image)
        for det in last_coco + last_helmet:
            key = det["label"]
            label_counts[key] = label_counts.get(key, 0) + 1
    heads = [
        {**d, "label": normalise_helmet_label(d["label"])} for d in last_helmet
    ]

    # Greedy IoU matching for head tracks.
    unmatched = dict(tracks)
    pairs = []
    for det in sorted(heads, key=lambda d: d["conf"], reverse=True):
        best_id, best_score = None, 0.25
        for tid, track in unmatched.items():
            score = iou(track["bbox"], det["bbox"])
            if score > best_score:
                best_id, best_score = tid, score
        if best_id is None:
            tid = next_id
            next_id += 1
            tracks[tid] = {"bbox": det["bbox"], "missed": 0}
        else:
            tid = best_id
            tracks[tid] = {"bbox": det["bbox"], "missed": 0}
            unmatched.pop(tid)
        pairs.append((tid, det))
        unique_tracks.add(tid)
    for tid in list(unmatched):
        tracks[tid]["missed"] += 1
        if tracks[tid]["missed"] > 15:
            del tracks[tid]

    frame = image.copy()
    cv2.line(frame, (0, line_y), (W, line_y), (21, 204, 250), 3)
    cv2.putText(frame, "counting line", (16, line_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (21, 204, 250), 2)
    for det in last_coco:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        color = (191, 212, 45) if det["label"] == "person" else (60, 146, 251)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

    for tid, det in pairs:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        trail = trails.setdefault(tid, deque(maxlen=14))
        trail.append((cx, cy))
        if len(trail) > 1:
            cv2.polylines(frame, [np.array(trail)], False, (255, 255, 255), 1)
        prev = previous_y.get(tid)
        previous_y[tid] = cy
        if prev is not None:
            direction = None
            if prev < line_y <= cy:
                direction = "down"
            elif prev > line_y >= cy:
                direction = "up"
            if direction and (tid, direction) not in counted:
                counted.add((tid, direction))
                crossed[direction] += 1

        window = votes.setdefault(tid, deque(maxlen=9))
        if index % 3 == 0:
            window.append(det["label"])
        no_helmet_votes = sum(1 for v in window if v == "no_helmet")
        if (
            tid not in emitted
            and len(window) >= 5
            and no_helmet_votes / len(window) > 0.6
        ):
            emitted.add(tid)
            evidence = WORK / f"evidence-track-{tid}.jpg"
            crop = image[max(0, y1 - 30):y2 + 60, max(0, x1 - 30):x2 + 30]
            if crop.size:
                cv2.imwrite(str(evidence), crop)
            events.append(
                {
                    "track_id": tid,
                    "frame_index": index,
                    "timestamp_s": round(index / FPS, 2),
                    "confidence": round(det["conf"], 3),
                    "votes_no_helmet": no_helmet_votes,
                    "votes_total": len(window),
                    "evidence": evidence.name,
                }
            )

        color = (60, 200, 60) if det["label"] == "helmet" else (40, 40, 230)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame, f"#{tid} {det['label']}", (x1, max(80, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
        )

    elapsed = time.perf_counter() - started
    cv2.rectangle(frame, (0, 0), (W, 64), (32, 23, 15), -1)
    cv2.putText(frame, "helmet-watch: YOLO11n + helmet model, tracking and voting",
                (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    cv2.putText(
        frame,
        f"frame {index + 1}/{len(frames)}  heads in frame: {len(pairs)}  "
        f"tracked: {len(unique_tracks)}  crossings: {crossed['down'] + crossed['up']}",
        (18, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (215, 200, 180), 1,
    )
    cv2.rectangle(frame, (W - 300, 78), (W - 16, 78 + 30 + 4 * 26), (32, 23, 15), -1)
    rows = [
        ("crossed line", str(crossed["down"] + crossed["up"])),
        ("no-helmet events", str(len(events))),
        ("helmet readings", str(label_counts.get("helmet", 0))),
        ("processing fps", f"{(index + 1) / elapsed:.1f}"),
    ]
    cv2.putText(frame, "LIVE STATS", (W - 286, 102),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 197, 148), 2)
    for i, (name, value) in enumerate(rows):
        y = 132 + i * 26
        cv2.putText(frame, name, (W - 286, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (224, 212, 200), 1)
        cv2.putText(frame, value, (W - 90, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.rectangle(frame, (0, H - 44), (W, H), (32, 23, 15), -1)
    cv2.putText(
        frame,
        "Real clip, real helmet model. Events need majority votes over "
        "several frames, one event per rider.",
        (18, H - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 230, 220), 1,
    )
    writer.write(frame)
    if len(pairs) > best[0]:
        best = (len(pairs), frame.copy())

writer.release()
elapsed = time.perf_counter() - started
if best[1] is not None:
    cv2.imwrite(str(WORK / "screenshot-kaggle.jpg"), best[1])

stats = {
    "machine": "Kaggle CPU",
    "frames_processed": len(frames),
    "unique_head_tracks": len(unique_tracks),
    "label_counts_on_inference_frames": label_counts,
    "crossings": crossed,
    "events": events,
    "processing_fps": round(len(frames) / elapsed, 2),
    "seconds": round(elapsed, 1),
    "benchmark": benchmark,
}
(WORK / "kaggle-stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))
