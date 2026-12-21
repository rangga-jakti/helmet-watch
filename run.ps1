# One-command demo on Windows PowerShell:
#   .\run.ps1
$ErrorActionPreference = "Stop"
if (-not (Test-Path ".venv")) { python -m venv .venv }
.\.venv\Scripts\python -m pip install -q -r requirements.txt
New-Item -ItemType Directory -Force models, data | Out-Null
if (-not (Test-Path "models\yolo11n.onnx")) {
    Invoke-WebRequest "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11n.onnx" -OutFile "models\yolo11n.onnx"
}
if (-not (Test-Path "data\sample-scooters.mp4")) {
    Invoke-WebRequest "https://videos.pexels.com/video-files/14552310/14552310-hd_1920_1080_50fps.mp4" -OutFile "data\sample-scooters.mp4"
}
.\.venv\Scripts\python scripts\run_demo.py --seconds 8 --fps 10
.\.venv\Scripts\python scripts\build_dashboard.py
Write-Host "Demo video: demo\helmet-watch-demo.mp4"
Write-Host "Dashboard:  dashboard.html"
