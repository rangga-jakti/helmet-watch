# helmet-watch

Traffic camera prototype that tracks riders, decides helmet status by
majority vote over several frames instead of trusting a single frame, and
records one violation event per rider into a small FastAPI backend.

![Demo screenshot](docs/screenshot.jpg)

## What it does

- Detects people and motorcycles with YOLO11n (ONNX Runtime, CPU).
- Tracks each rider with a stable id, motion trail, and a counting line
  that totals crossings per direction.
- Votes on helmet status per track over a sliding window. One flicker
  frame cannot create a violation, and one rider cannot create two events.
- Stores confirmed events in SQLite with an evidence crop, and serves
  them through FastAPI: `/health`, `/events`, `/stats`, `/events.csv`.
- Ships a one-page static dashboard (`dashboard.html`) built from the
  event database.

## Run the demo

Windows PowerShell:

```powershell
.\run.ps1
```

Linux or macOS:

```bash
./run.sh
```

That creates a virtual environment, installs dependencies, downloads the
model and the sample clip, then writes `demo/helmet-watch-demo.mp4` and
`dashboard.html`. You need Python 3.10+ and ffmpeg on PATH.

Run the API afterwards:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\uvicorn helmet_watch.api:app --port 8000
```

```bash
PYTHONPATH=src .venv/bin/uvicorn helmet_watch.api:app --port 8000
```

## Measured numbers

Local cloud CPU, 60 frames of the sample clip, same machine back to back
(`scripts/benchmark.py`):

| Strategy | Processing fps | Avg detections per frame |
| --- | ---: | ---: |
| Full frame every frame | 1.78 | 6.5 |
| Tiled 3x2 every 3rd frame, tracker carries boxes between | 1.21 | 59.4 |

Tiling is slower per frame and finds about nine times more riders,
because riders in traffic footage are small and a whole 1280x720 frame
shrunk into the model input loses most of them. Frame skipping pays part
of the tiling cost back. These are processing numbers on a small shared
CPU, not real-time claims.

Demo run on the same clip: 80 frames processed, 280 tracks created
(dense traffic churns ids, see limitations), 24 person crossings and 8
motorcycle crossings of the counting line.

### Kaggle CPU run with a real helmet model

The heavy run also ran on Kaggle CPU (`scripts/kaggle_run.py`, private
kernel `miranggajakti/helmet-watch-cpu`), adding a public helmet/no-helmet
detector next to YOLO11n. Same clip, 80 frames:

- 1,333 helmet readings and 5 no_helmet readings on inference frames.
- 18 counting line crossings (16 down, 2 up), 312 head tracks.
- 0 confirmed violation events. Riders in this clip are almost all
  helmeted, and the few no_helmet readings never won a majority vote on
  one track, so the system recorded nothing instead of guessing.
- Processing speed 1.6 fps for the full pipeline.
- Benchmark on 30 frames: full frame every frame ran 3.35 fps with 18.0
  average detections; tiled helmet inference every 3rd frame ran 1.13 fps
  with 47.2 average detections. Tiling trades speed for seeing small
  riders, frame skipping pays part of it back.

The showcase video (`demo/helmet-watch-showcase.mp4`) joins that real
Kaggle segment with the labelled synthetic voting segment.

## Configuration

`config.toml` holds the knobs a real install would tune per camera:
detector confidence, voting window and threshold, counting line position,
counting zone, and how often tiled inference runs.

## Architecture

```
video frames
  -> YOLO11n tiled detection (person, motorcycle)
  -> IoU tracker (stable ids, trails)
  -> helmet readings associated to riders
  -> majority voting per track (one event per violator)
  -> SQLite event store + evidence crops
  -> FastAPI (/events, /stats, /events.csv) and static dashboard
```

The pipeline consumes detections, not pixels, so the logic is unit tested
with synthetic detections and the detector is a replaceable part.

## Honest limitations

- The base COCO model has no helmet class, so the local demo records
  zero violation events on the real clip and says so on screen. The
  Kaggle run adds a helmet-trained model and reads helmets on real
  footage, but that clip produced no confirmed violation either, so a
  real recorded event with evidence crop is still unproven. The event
  path itself is proven in the labelled synthetic segment and unit tests.
- The tracker is a small greedy IoU tracker, not ByteTrack. In dense,
  slow traffic ids churn more than a production tracker would allow,
  which is why the demo creates 280 tracks for far fewer real riders.
- Detection quality depends heavily on frame quality. Re-encoding frames
  at low JPEG quality dropped tiled detections from dozens per frame to
  almost none in testing, so frames are extracted at high quality.
- This is a portfolio prototype, not an enforcement system. No accuracy
  claim is made for helmet decisions on real footage yet.

## Sources and licenses

- Sample video: "Scooters and Cars on Street" by Dimas Prasetya on
  Pexels, free license.
  https://www.pexels.com/video/scooters-and-cars-on-street-14552310/
- YOLO11n ONNX export: unileon-robotics/YOLO11-ONNX on Hugging Face,
  derived from Ultralytics YOLO11 weights under AGPL-3.0.
  https://huggingface.co/unileon-robotics/YOLO11-ONNX
- Helmet detector weights: Samarjitkashyp/helmet-detection on GitHub,
  MIT licensed code; weights derived from Ultralytics YOLOv8 under
  AGPL-3.0 with datasets under CC BY 4.0 and MIT, per the project page.
  https://github.com/Samarjitkashyp/helmet-detection

## Tests

```bash
.venv/bin/python -m pytest -q
```

27 tests cover voting, tracking, counting, configuration, the pipeline,
and the API.
