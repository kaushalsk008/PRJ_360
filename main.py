"""
SignalSync - Adaptive Traffic Signal System Main Processing Loop.

Connects detector, dynamic per-clip lane assignment, priority scoring,
signal state machine, SQLite run-isolated telemetry logging, and real-time pacing.
"""
import argparse
import csv
import datetime
import os
import sys
import time
import cv2

from detector import VehicleDetector
from lanes import load_clip_config, assign_lane
from signal_controller import SignalController, MIN_GREEN, MAX_GREEN, AMBER_TIME
from db import DatabaseManager


def run(
    input_path: str,
    output_path: str = "annotated_output.mp4",
    log_path: str = "frame_log.csv",
    db_path: str = "signalsync.db",
    config_path: str = None,
    run_id: str = None,
    conf: float = 0.25,
    imgsz: int = 960,
    realtime: bool = False,
    show: bool = False,
):
    if not run_id:
        run_id = f"run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    clip_basename = os.path.basename(input_path)
    print(f"[*] Initializing SignalSync [Run ID: {run_id}]...")
    print(f"    - Input Video: {input_path}")
    print(f"    - Detector: YOLOv8n (conf={conf}, imgsz={imgsz})")

    # Load dynamic per-clip configuration (lane zones & timings)
    cfg = load_clip_config(config_path or input_path)
    lanes = cfg["lanes"]
    lane_colors = cfg["lane_colors"]
    timings = cfg.get("timings", {})

    min_green = timings.get("min_green", MIN_GREEN)
    max_green = timings.get("max_green", MAX_GREEN)
    amber_time = timings.get("amber_time", AMBER_TIME)
    switch_margin = timings.get("switch_margin", 1.2)

    print(f"    - Calibrated Lanes: {list(lanes.keys())}")
    print(f"    - Timings: MinGreen={min_green}s, MaxGreen={max_green}s, Amber={amber_time}s, Margin={switch_margin}")
    print(f"    - Database: {db_path} (WAL mode, isolated run_id)")
    print(f"    - Real-time throttling: {'ENABLED' if realtime else 'DISABLED'}")

    db = DatabaseManager(db_path=db_path)
    db.start_run(run_id, clip_basename)

    detector = VehicleDetector(conf=conf, imgsz=imgsz)
    lane_keys = list(lanes.keys())

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        db.complete_run(run_id, "error")
        raise SystemExit(f"Could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dt = 1.0 / fps

    controller = SignalController(
        lanes=lane_keys,
        fps=fps,
        min_green=min_green,
        max_green=max_green,
        amber_time=amber_time,
        switch_margin=switch_margin
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    lane_log_batch = []
    csv_rows = []

    print(f"[*] Processing {total_frames} frames ({total_frames / fps:.2f}s) at {fps:.1f} FPS...")

    try:
        while True:
            loop_start = time.time()
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            sim_time = frame_idx / fps

            # 1. Detect vehicles
            detections = detector.detect(frame)
            lane_counts = {name: 0 for name in lane_keys}

            # 2. Assign detections to lanes & draw boxes
            for det in detections:
                cx, cy = det["centroid"]
                lane = assign_lane(cx, cy, lanes=lanes)
                x1, y1, x2, y2 = det["box"]

                color = lane_colors.get(lane, (200, 200, 200)) if lane else (140, 140, 140)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                if lane:
                    lane_counts[lane] += 1

            # 3. Update Signal Controller State Machine (frame-count based)
            state, active_green, next_green, time_left, event_reason, event_lane = controller.update(
                frame_idx=frame_idx,
                raw_counts=lane_counts
            )

            if event_reason:
                print(f"[t={sim_time:5.2f}s | Frame {frame_idx:4d}] {state:5s} ({event_lane}) -> {event_reason}")
                db.log_signal_event(run_id, sim_time, state, event_lane, event_reason)

            # 4. Database logging
            # Batch lane_log every 5 frames
            if frame_idx % 5 == 0:
                for l_name in lane_keys:
                    lane_log_batch.append((
                        round(sim_time, 2),
                        frame_idx,
                        l_name,
                        lane_counts[l_name],
                        controller.scores[l_name]
                    ))
                if len(lane_log_batch) >= 15:
                    db.log_lane_batch(run_id, lane_log_batch)
                    lane_log_batch.clear()

            # Update live_status table every frame with rich per-lane data and run_id
            db.update_live_status(
                run_id=run_id,
                sim_time=sim_time,
                frame=frame_idx,
                state=state,
                green_lane=active_green,
                next_green_lane=next_green,
                time_left=time_left,
                lanes_data=controller.get_per_lane_payload()
            )

            # 5. Draw Annotations on Frame
            for name, rect in lanes.items():
                x1, y1, x2, y2 = rect
                is_green_lane = (name == active_green and state == "GREEN")
                border_w = 3 if is_green_lane else 1
                box_col = (0, 255, 0) if is_green_lane else lane_colors.get(name, (200, 200, 200))
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_col, border_w)

                lbl = f"{name}: {lane_counts[name]} (sc:{controller.scores[name]:.1f})"
                cv2.putText(frame, lbl, (x1 + 6, y1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_col, 2)

            # Signal Status Banner
            if state == "GREEN":
                status_text = f"SIGNAL: GREEN [{active_green.upper()}]  ({time_left:.1f}s left)"
                status_color = (0, 255, 0)
            else:  # AMBER
                target_str = f" -> {next_green.upper()}" if next_green else ""
                status_text = f"SIGNAL: AMBER [{active_green.upper()}{target_str}]  ({time_left:.1f}s left)"
                status_color = (0, 215, 255)

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, height - 55), (width, height), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            cv2.putText(frame, status_text, (16, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2)

            video_writer.write(frame)

            if show:
                cv2.imshow("SignalSync", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if log_path:
                csv_rows.append({
                    "run_id": run_id,
                    "frame": frame_idx,
                    "sim_time": round(sim_time, 2),
                    "state": state,
                    "green_lane": active_green,
                    "time_left": time_left,
                    **{f"{n}_count": lane_counts[n] for n in lane_keys},
                    **{f"{n}_score": controller.scores[n] for n in lane_keys},
                })

            if realtime:
                proc_time = time.time() - loop_start
                sleep_duration = max(0.0, dt - proc_time)
                if sleep_duration > 0:
                    time.sleep(sleep_duration)

        if lane_log_batch:
            db.log_lane_batch(run_id, lane_log_batch)

        db.complete_run(run_id, "finished")
        print(f"[*] Complete [Run: {run_id}]: Processed {frame_idx} frames.")

    except Exception as exc:
        db.complete_run(run_id, "error")
        raise exc
    finally:
        cap.release()
        video_writer.release()
        if show:
            cv2.destroyAllWindows()

    if log_path and csv_rows:
        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SignalSync Adaptive Traffic Signal Processor")
    parser.add_argument("--input", default="clips/clip.mp4", help="Path to input video")
    parser.add_argument("--config", default=None, help="Path to per-clip JSON configuration")
    parser.add_argument("--run-id", default=None, help="Unique identifier for this execution run")
    parser.add_argument("--output", default="annotated_output.mp4", help="Path for output annotated video")
    parser.add_argument("--log", default="frame_log.csv", help="Path for CSV log")
    parser.add_argument("--db", default="signalsync.db", help="Path for SQLite database")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=960, help="YOLO inference image size")
    parser.add_argument("--realtime", action="store_true", help="Throttle processing to 1x real-time speed for live dashboard demo")
    parser.add_argument("--show", action="store_true", help="Display live preview window")
    args = parser.parse_args()

    # Fallback to clip.mp4 if clips/clip.mp4 isn't found
    input_file = args.input
    if not os.path.exists(input_file) and os.path.exists("clip.mp4"):
        input_file = "clip.mp4"

    run(
        input_path=input_file,
        config_path=args.config,
        run_id=args.run_id,
        output_path=args.output,
        log_path=args.log,
        db_path=args.db,
        conf=args.conf,
        imgsz=args.imgsz,
        realtime=args.realtime,
        show=args.show
    )
