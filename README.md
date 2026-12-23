# helmet-watch

Traffic camera prototype that tracks riders, decides helmet status by
majority vote over several frames instead of trusting a single frame, and
records one violation event per rider into a small FastAPI backend.

![Demo screenshot](docs/screenshot.jpg)

## What it does

- Detects people and motorcycles with YOLO11n (ONNX Runtime, CPU).
- Tracks each rider with a stable id, motion trail, and a counting line
  that totals crossings per direction.
- Votes on helmet status per person track over a sliding window. One
  flicker frame cannot create a violation, one rider cannot create two
  events, and one helmet reading is assigned to exactly one rider, so a
  bare head cannot vote on the person and the motorcycle box at once.
  Event confidence is the helmet model reading confidence, not the
  rider detector score.
- Stores confirmed events in SQLite with an evidence crop, and serves
  them through FastAPI: `/health`, `/events`, `/stats`, `/events.csv`.
  Event listing and CSV export accept `min_confidence`, `since_s`, and
  `until_s` filters.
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

Showcase v2 (`demo/helmet-watch-showcase-v2.mp4`, 20.7 seconds) opens
with a quiet street clip where only a few motorcycles are in frame, so
boxes and ids read one by one: "Three people on motorcycles are riding
down the street" by Wavy. revolution on Pexels, free license. On Kaggle
CPU at 6.69 processing fps, 47 frames produced 47 no-helmet readings
against 3 helmet readings and 2 confirmed violation events with
evidence crops, track 1 at 5 of 5 no-helmet votes (87 percent
confidence) and track 2 at 4 of 5 (37 percent), with the voting
threshold unchanged. It then shows the dense Kaggle segment, the
evidence crops, and the labelled synthetic voting segment. One honest
failure from the same session: a backlit full-face helmet clip was
misread as no-helmet often enough to confirm false events, so that
segment was dropped instead of shown as a success.

Showcase v3 (`demo/helmet-watch-showcase-v3.mp4`, 25.2 seconds) uses
three real Indonesia clips, processed on Kaggle CPU with the voting
threshold unchanged (window 9, minimum 5 votes, strict majority above
0.6). It opens with a motovlog POV from the back of a motorcycle in
Jakarta: 80 frames, 19 helmet readings against 1 no-helmet reading,
4 head tracks, 0 confirmed violations, 5.73 processing fps. Then a
quiet Indonesia road with only a few motorcycles (the source page says
Indonesia and does not state the city, so no city is claimed): 70
frames, 2 helmet readings, 0 no-helmet readings, 0 confirmed
violations, 5.91 processing fps. Then dense Jakarta traffic: 90
frames, 134 helmet readings against 1 no-helmet reading, 66 head
tracks, 2 counting line crossings, 0 confirmed violations, 5.95
processing fps. Zero events is the honest result here: these riders
wore helmets, and the single stray no-helmet readings never won a
majority vote.

Showcase v4 (`demo/helmet-watch-showcase-v4.mp4`, 28.6 seconds,
assembled by `scripts/build_showcase_v4.py` from the annotated segments
above, no reprocessing) is the posting cut: motovlog POV Jakarta, quiet
Indonesia road, dense Jakarta traffic, then the stock violator clip from
v2 with its evidence card. The three home clips produced 0 confirmed
violations. The violator clip is stock footage from outside Indonesia,
labelled as such on screen, and it produced the 2 confirmed events
above. The synthetic segment and the zero-events end card were dropped
from this cut so the story stays in one pass.

Showcase v5 (`demo/helmet-watch-showcase-v5.mp4`, 28.6 seconds,
assembled by `scripts/build_showcase_v5.py`) replaces only the motovlog
segment. The camera now faces the road from the handlebars instead of
recording a helmet from behind: a forward-facing scooter POV through
Bali gates in Indonesia, processed on Kaggle CPU by
`scripts/kaggle_motovlog_bali_v5.py` with the voting threshold unchanged.
80 frames produced 2 helmet readings, 0 no-helmet readings, 1 head
track, and 0 confirmed violations at 4.86 processing fps. Honest note:
those 2 helmet readings are the model misreading the handlebar mount in
the foreground, not a rider ahead, and no event came from them. The
quiet Indonesia road, dense Jakarta traffic, and labelled stock
violator segments are unchanged from v4. No Jakarta claim is made for
the Bali clip; it is labelled Bali, Indonesia on screen.

Showcase v6 (`demo/helmet-watch-showcase-v6.mp4`, 27.6 seconds,
assembled by `scripts/build_showcase_v6.py`) replaces only the first
segment of v5. It opens with a forward road POV on a real Indonesia
street under national flags, processed on Kaggle CPU by
`scripts/kaggle_road_pov_indonesia_v6.py` with the voting threshold
unchanged. No handlebars are visible in the source clip, so it is
labelled road POV, not motovlog. 70 frames produced 133 helmet
readings against 42 no-helmet readings, 75 head tracks, and 1
confirmed violation at 5.66 processing fps: track 13, a hooded rider
without a helmet ahead on the left, 4 of 5 no-helmet votes at 84
percent confidence, with an evidence crop. The quiet Indonesia road,
dense Jakarta traffic, and labelled stock violator segments are
unchanged from v5. An earlier candidate for this slot, a Bali
timelapse with a bare-headed rider ahead, produced only 1 no-helmet
reading in 60 frames and no event, so it was not used.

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
  footage. The dense clip produced no confirmed violation, while the
  quiet street clip in showcase v2 produced 2 confirmed events with
  evidence crops. A backlit full-face helmet was also misread as
  no-helmet in testing, so false positives on hard lighting are real.
- The tracker is a small greedy IoU tracker, not ByteTrack. In dense,
  slow traffic ids churn more than a production tracker would allow,
  which is why the demo creates 280 tracks for far fewer real riders.
- Detection quality depends heavily on frame quality. Re-encoding frames
  at low JPEG quality dropped tiled detections from dozens per frame to
  almost none in testing, so frames are extracted at high quality.
- This is a portfolio prototype, not an enforcement system. No accuracy
  claim is made for helmet decisions on real footage yet.
- The API has no authentication, including `POST /events`. Run it on
  localhost or behind your own auth proxy; do not expose it as is.

## License

Code in this repository is MIT licensed, see `LICENSE`. Third-party
models, weights, and clips keep their own licenses below.

## Sources and licenses

- Sample video: "Scooters and Cars on Street" by Dimas Prasetya on
  Pexels, free license.
  https://www.pexels.com/video/scooters-and-cars-on-street-14552310/
- Quiet street video: "Three people on motorcycles are riding down the
  street" by Wavy. revolution on Pexels, free license.
  https://www.pexels.com/video/three-people-on-motorcycles-are-riding-down-the-street-28097102/
- Road POV video in showcase v6: "Busy Indonesian Street with
  Motorbikes" by Enam Sape on Pexels, free license. The page
  description says "Motorbikes in Indonesia ride under national flags
  on a sunny day." Labelled Indonesia; no city is claimed.
  https://www.pexels.com/video/busy-indonesian-street-with-motorbikes-39424526/
- Motovlog POV video in showcase v5: "Scenic Scooter Ride through
  Iconic Bali Gates" by Alfa on Pexels, free license. The page
  description says "Experience a vibrant scooter ride through Bali's
  majestic gates on a sunny day", and its tags include Bali Indonesia
  and Pov Driving. Labelled Bali, Indonesia, not Jakarta.
  https://www.pexels.com/video/scenic-scooter-ride-through-iconic-bali-gates-33968165/
- Motovlog POV video in showcase v3 and v4: "POV you are riding Grab
  Bike in Jakarta" by Afif Ramdhasuma on Pexels, free license. The page
  description says "Experience a motorbike taxi ride through busy
  Jakarta streets."
  https://www.pexels.com/video/pov-you-are-riding-grab-bike-in-jakarta-18900629/
- Quiet road video: "Street View of Quiet Urban Road in Indonesia" by
  Irawan Aji on Pexels, free license. The page description says
  "Explore a serene urban street in Indonesia"; the city is not stated
  on the page, so none is claimed here.
  https://www.pexels.com/video/street-view-of-quiet-urban-road-in-indonesia-32027206/
- Dense traffic video: "Busy Jakarta Traffic on a Cloudy Day" by
  Johan PamZ on Pexels, free license. The page description says
  "Traffic congestion in Jakarta with cars, buses, and motorcycles on
  a busy road."
  https://www.pexels.com/video/busy-jakarta-traffic-on-a-cloudy-day-34698196/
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

48 tests cover voting, tracking, counting, configuration validation, the
pipeline, one-reading-one-rider association, evidence handling, the API
input bounds and filters, and CSV export safety. CI runs them on Python
3.11 and 3.12.
