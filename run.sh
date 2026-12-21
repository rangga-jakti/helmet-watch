#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
mkdir -p models data
[ -f models/yolo11n.onnx ] || curl -sL -o models/yolo11n.onnx \
  https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11n.onnx
[ -f data/sample-scooters.mp4 ] || curl -sL -o data/sample-scooters.mp4 \
  https://videos.pexels.com/video-files/14552310/14552310-hd_1920_1080_50fps.mp4
.venv/bin/python scripts/run_demo.py --seconds 8 --fps 10
.venv/bin/python scripts/build_dashboard.py
echo "Demo video: demo/helmet-watch-demo.mp4"
echo "Dashboard:  dashboard.html"
