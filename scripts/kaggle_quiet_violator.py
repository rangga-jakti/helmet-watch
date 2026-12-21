"""Kaggle CPU: quiet-road and no-helmet segments for helmet-watch showcase v2.

Clips (Pexels free license):
- "Man Riding a Motorcycle" by Anastasia Shuraeva,
  https://www.pexels.com/video/man-riding-a-motorcycle-9606783/
- "Three people on motorcycles are riding down the street" by
  Wavy. revolution,
  https://www.pexels.com/video/three-people-on-motorcycles-are-riding-down-the-street-28097102/
Helmet weights: Samarjitkashyp/helmet-detection (MIT code; weights derived
from Ultralytics YOLOv8 under AGPL-3.0, datasets CC BY 4.0 and MIT).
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
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)

FILES = {
    "quiet.mp4": "https://videos.pexels.com/video-files/9606783/9606783-hd_1280_720_25fps.mp4",
    "violator.mp4": "https://videos.pexels.com/video-files/28097102/12297157_1920_1080_50fps.mp4",
    "helmet-best.pt": "https://raw.githubusercontent.com/Samarjitkashyp/helmet-detection/main/backend/models/best.pt",
}
for name, url in FILES.items():
    target = WORK / name
    if not target.exists():
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36",
            "Referer": "https://www.pexels.com/",
        })
        with urllib.request.urlopen(req) as r, open(target, "wb") as fh:
            fh.write(r.read())
    print(name, target.stat().st_size, flush=True)

import cv2
import numpy as np
from ultralytics import YOLO

W, H, FPS = 1280, 720, 10
coco = YOLO("yolo11n.pt")
helmet_model = YOLO(str(WORK / "helmet-best.pt"))
print("helmet classes", helmet_model.names)


def load_frames(path, start_s, count):
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames, index = [], 0
    while len(frames) < count:
        ok, frame = cap.read()
        if not ok:
            break
        t = index / src_fps
        index += 1
        if t < start_s:
            continue
        if not frames or t >= start_s + len(frames) / FPS:
            frames.append(cv2.resize(frame, (W, H)))
    cap.release()
    return frames


def run_model(model, image, conf=0.25, classes=None):
    result = model.predict(image, imgsz=640, conf=conf, classes=classes, verbose=False)[0]
    return [{
        "label": model.names[int(b.cls[0])],
        "conf": float(b.conf[0]),
        "bbox": tuple(float(v) for v in b.xyxy[0]),
    } for b in result.boxes]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0:
        return 0.0
    area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / area


def norm(label):
    label = label.lower().replace("-", "_").replace(" ", "_")
    return "no_helmet" if ("no" in label or "without" in label) else "helmet"


def process(name, frames, title, caption):
    tracks, votes, trails, previous_y = {}, {}, {}, {}
    next_id, emitted, events, counted = 1, set(), [], set()
    crossed = {"down": 0, "up": 0}
    label_counts, unique = {}, set()
    line_y = int(0.72 * H)
    last_coco, last_heads = [], []
    writer = cv2.VideoWriter(str(WORK / f"{name}.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    started = time.perf_counter()
    best = (-1, None)
    for index, image in enumerate(frames):
        inference = index % 2 == 0
        if inference:
            last_coco = run_model(coco, image, classes=[0, 3])
            last_heads = [{**d, "label": norm(d["label"])}
                          for d in run_model(helmet_model, image)]
            for det in last_coco + last_heads:
                label_counts[det["label"]] = label_counts.get(det["label"], 0) + 1
        unmatched = dict(tracks)
        pairs = []
        for det in sorted(last_heads, key=lambda d: d["conf"], reverse=True):
            best_id, best_score = None, 0.2
            for tid, track in unmatched.items():
                score = iou(track["bbox"], det["bbox"])
                if score > best_score:
                    best_id, best_score = tid, score
            if best_id is None:
                tid = next_id; next_id += 1
            else:
                tid = best_id; unmatched.pop(tid)
            tracks[tid] = {"bbox": det["bbox"], "missed": 0}
            pairs.append((tid, det)); unique.add(tid)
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
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{det['label']} {det['conf']:.0%}",
                        (x1, max(84, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        for tid, det in pairs:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            trail = trails.setdefault(tid, deque(maxlen=14)); trail.append((cx, cy))
            if len(trail) > 1:
                cv2.polylines(frame, [np.array(trail)], False, (255, 255, 255), 2)
            prev = previous_y.get(tid); previous_y[tid] = cy
            if prev is not None:
                direction = "down" if prev < line_y <= cy else "up" if prev > line_y >= cy else None
                if direction and (tid, direction) not in counted:
                    counted.add((tid, direction)); crossed[direction] += 1
            window = votes.setdefault(tid, deque(maxlen=9))
            if inference:
                window.append(det["label"])
            no_votes = sum(1 for v in window if v == "no_helmet")
            if tid not in emitted and len(window) >= 5 and no_votes / len(window) > 0.6:
                emitted.add(tid)
                evidence = WORK / f"evidence-{name}-track-{tid}.jpg"
                crop = image[max(0, y1-40):y2+80, max(0, x1-40):x2+40]
                if crop.size:
                    cv2.imwrite(str(evidence), crop)
                events.append({"track_id": tid, "frame_index": index,
                               "timestamp_s": round(index / FPS, 2),
                               "confidence": round(det["conf"], 3),
                               "votes_no_helmet": no_votes,
                               "votes_total": len(window),
                               "evidence": evidence.name})
            color = (60, 200, 60) if det["label"] == "helmet" else (40, 40, 230)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(frame, f"#{tid} {det['label']}", (x1, max(84, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        elapsed = time.perf_counter() - started
        cv2.rectangle(frame, (0, 0), (W, 64), (32, 23, 15), -1)
        cv2.putText(frame, title, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        cv2.putText(frame,
                    f"frame {index+1}/{len(frames)}  heads in frame: {len(pairs)}  "
                    f"tracked: {len(unique)}  crossings: {crossed['down']+crossed['up']}",
                    (18, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (215, 200, 180), 1)
        cv2.rectangle(frame, (W-300, 78), (W-16, 78+30+4*26), (32, 23, 15), -1)
        rows = [("crossed line", str(crossed["down"]+crossed["up"])),
                ("no-helmet events", str(len(events))),
                ("helmet readings", str(label_counts.get("helmet", 0))),
                ("processing fps", f"{(index+1)/elapsed:.1f}")]
        cv2.putText(frame, "LIVE STATS", (W-286, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 197, 148), 2)
        for i, (label, value) in enumerate(rows):
            y = 132 + i * 26
            cv2.putText(frame, label, (W-286, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (224, 212, 200), 1)
            cv2.putText(frame, value, (W-90, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.rectangle(frame, (0, H-44), (W, H), (32, 23, 15), -1)
        cv2.putText(frame, caption, (18, H-16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 230, 220), 1)
        writer.write(frame)
        if len(pairs) > best[0]:
            best = (len(pairs), frame.copy())
    writer.release()
    elapsed = time.perf_counter() - started
    if best[1] is not None:
        cv2.imwrite(str(WORK / f"screenshot-{name}.jpg"), best[1])
    stats = {"clip": name, "frames_processed": len(frames),
             "unique_head_tracks": len(unique),
             "label_counts_on_inference_frames": label_counts,
             "crossings": crossed, "events": events,
             "processing_fps": round(len(frames)/elapsed, 2),
             "seconds": round(elapsed, 1)}
    print(json.dumps(stats), flush=True)
    return stats


all_stats = {}
all_stats["quiet"] = process(
    "quiet-annotated", load_frames(WORK / "quiet.mp4", 1.0, 60),
    "helmet-watch: quiet road, one rider, readable ids",
    "Real clip. Majority voting over several frames, one event per rider.")
all_stats["violator"] = process(
    "violator-annotated", load_frames(WORK / "violator.mp4", 0.0, 47),
    "helmet-watch: riders without helmets, voting decides",
    "Real clip. Event only after majority no-helmet votes, one per rider.")
(WORK / "quiet-violator-stats.json").write_text(json.dumps(all_stats, indent=2))
print("DONE", json.dumps(all_stats))
