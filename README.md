# SignalSync — Adaptive Traffic Signal Control System

SignalSync is an intelligent computer vision-based traffic signal control system designed to replace rigid timer-based traffic lights with dynamic signal prioritization based on real-time vehicle density, waiting times, and anti-starvation guarantees.

---

## Architecture Overview

SignalSync is built with a modular architecture:
- `detector.py`: YOLOv8n vehicle inference engine (`conf=0.25, imgsz=960`) with auto-caching.
- `lanes.py`: Dynamic geometric assignment and per-clip JSON configuration loader.
- `scoring.py`: Transparent priority scoring formula: $\text{Score} = (\text{Count} \times W_{\text{count}}) + (\text{Wait} \times W_{\text{wait}})$.
- `signal_controller.py`: Discrete frame-count state machine with Option B Anti-Starvation bounded wait cap, tie-breaking, and switching margin.
- `db.py`: High-concurrency SQLite WAL database with run-isolated telemetry (`lane_log`, `signal_events`, `live_status`, `runs`).
- `app.py`: Flask dashboard and process controller (bound strictly to `127.0.0.1:5001`).
- `main.py`: Main processing loop with `--realtime` throttling.
- `cache_detections.py`: Offline detection and vehicle arrival caching with IoU tracking.
- `simulate.py`: Queue-discharged simulation and multi-baseline evaluation suite.
- `evaluate_accuracy.py`: Ground-truth detection accuracy audit tool.

---

## Quickstart

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Launch the Web Dashboard
```bash
python3 app.py --port 5001
```
Open **[http://127.0.0.1:5001](http://127.0.0.1:5001)** in your browser.
*(Note: Port 5001 is used to avoid macOS AirPlay Receiver port 5000 collisions).*

From the dashboard:
- Select a calibrated clip from the dropdown.
- Click **"▶ Start Real-Time Run"** to launch video processing.
- Monitor phase countdowns, traffic light rig, dynamic lane cards, Chart.js trends, and scrolling transition logs.

### 3. Command-Line Processing
Run the detection pipeline directly with real-time 1× pacing:
```bash
python3 main.py --input clips/clip.mp4 --realtime
```

---

## Calibration for New Clips

To calibrate lane boundaries for any new video footage:
1. Place the new `.mp4` file in `clips/` (e.g. `clips/intersection.mp4`).
2. Run the lane calibration utility:
   ```bash
   python calibrate_lanes.py --input clips/intersection.mp4
   ```
3. Save the resulting lane coordinates into `clips/intersection.json`. The web dashboard will automatically detect the clip as calibrated!

---

## Evaluation & Benchmarks (Phase 6)

### Cache Vehicle Detections
```bash
python3 cache_detections.py --input clips/clip.mp4 --output counts.csv
```

### Run Queue Simulation & Baseline Comparison
```bash
python3 simulate.py --cache counts.csv --clip clips/clip.mp4
```
Simulates true queue arrivals and saturation discharge (1 veh / 2.0s green), comparing SignalSync against an exhaustive suite of fixed-time green durations (3s–7s) across all initial phase offsets.

### Run Detection Accuracy Audit
```bash
python3 evaluate_accuracy.py
```
Audits YOLOv8n predictions against ground-truth vehicle counts across 10 sample frames (MAE: 0.90 vehicles/frame).

---

## Methodology Limitations

1. **Short Clip Duration:** 10.33s clips provide a prototype proof-of-concept comparison (~1 signal cycle) rather than multi-hour statistical convergence.
2. **Open-Loop Video Replay:** Real-world traffic does not physically react on video; arrival-queue discharge modeling bridges this analytically.
3. **Occlusion & Single Camera Angle:** Two-wheelers shielded directly behind buses in mixed traffic can be occluded from a single perspective.
