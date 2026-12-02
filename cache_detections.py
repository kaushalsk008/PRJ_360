"""
Offline Detection & Vehicle Arrival Caching for SignalSync.
Runs YOLO once with IoU tracking, extracts per-lane vehicle counts and new arrivals,
and stores them in counts.csv with metadata & lane hash hygiene.
"""
import argparse
import csv
import hashlib
import json
import os
import cv2

from detector import VehicleDetector
from lanes import load_clip_config, assign_lane


def compute_iou(boxA, boxB):
    """Calculates Intersection-over-Union between two boxes [x1, y1, x2, y2]."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / float(areaA + areaB - inter + 1e-6)


class LightweightTracker:
    """Greedy IoU & centroid tracker for vehicle arrival logging."""
    def __init__(self, iou_thresh: float = 0.25, max_age: int = 15):
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.next_id = 1
        self.tracks = {}  # {track_id: {"box": box, "centroid": (cx, cy), "age": 0}}

    def update(self, detections: list) -> list:
        """
        Matches incoming detections to tracks.
        Returns list of detections enriched with 'track_id'.
        """
        # Increment age
        for tid in list(self.tracks.keys()):
            self.tracks[tid]["age"] += 1
            if self.tracks[tid]["age"] > self.max_age:
                del self.tracks[tid]

        matched_tracks = set()
        assigned_dets = []

        for det in detections:
            d_box = det["box"]
            best_iou = 0.0
            best_tid = None

            for tid, t_data in self.tracks.items():
                if tid in matched_tracks:
                    continue
                iou = compute_iou(d_box, t_data["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is not None and best_iou >= self.iou_thresh:
                matched_tracks.add(best_tid)
                self.tracks[best_tid]["box"] = d_box
                self.tracks[best_tid]["centroid"] = det["centroid"]
                self.tracks[best_tid]["age"] = 0
                assigned_dets.append({**det, "track_id": best_tid})
            else:
                new_id = self.next_id
                self.next_id += 1
                self.tracks[new_id] = {
                    "box": d_box,
                    "centroid": det["centroid"],
                    "age": 0
                }
                assigned_dets.append({**det, "track_id": new_id})

        return assigned_dets


def cache_detections(input_path: str, output_csv: str = "counts.csv", conf: float = 0.25, imgsz: int = 960):
    if not os.path.exists(input_path):
        if os.path.exists("clip.mp4"):
            input_path = "clip.mp4"
        else:
            raise FileNotFoundError(f"Video clip not found: {input_path}")

    print(f"[*] Starting Detection Caching...")
    print(f"    - Input Video: {input_path}")

    cfg = load_clip_config(input_path)
    lanes = cfg["lanes"]
    lane_keys = list(lanes.keys())

    # Compute lane hash for cache hygiene
    lane_hash = hashlib.sha256(json.dumps(lanes, sort_keys=True).encode()).hexdigest()[:12]
    print(f"    - Calibrated Lanes: {lane_keys} (Hash: {lane_hash})")

    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    detector = VehicleDetector(conf=conf, imgsz=imgsz)
    tracker = LightweightTracker(iou_thresh=0.25)

    # Track which IDs have already arrived in each lane
    seen_track_lane = {k: set() for k in lane_keys}

    records = []
    frame_idx = 0

    print(f"[*] Processing {total_frames} frames ({total_frames / fps:.2f}s)...")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        sim_time = frame_idx / fps

        # 1. Detect and Track
        raw_dets = detector.detect(frame)
        tracked_dets = tracker.update(raw_dets)

        lane_counts = {k: 0 for k in lane_keys}
        lane_arrivals = {k: 0 for k in lane_keys}

        for det in tracked_dets:
            cx, cy = det["centroid"]
            lane = assign_lane(cx, cy, lanes=lanes)
            if lane:
                lane_counts[lane] += 1
                tid = det["track_id"]
                if tid not in seen_track_lane[lane]:
                    seen_track_lane[lane].add(tid)
                    lane_arrivals[lane] += 1

        row = {
            "frame": frame_idx,
            "sim_time": round(sim_time, 2),
            **{f"{k}_count": lane_counts[k] for k in lane_keys},
            **{f"{k}_arrivals": lane_arrivals[k] for k in lane_keys},
        }
        records.append(row)

    cap.release()

    # Write counts.csv with metadata headers
    with open(output_csv, "w", newline="") as f:
        f.write(f"# clip: {os.path.basename(input_path)}\n")
        f.write(f"# fps: {fps}\n")
        f.write(f"# total_frames: {total_frames}\n")
        f.write(f"# lane_hash: {lane_hash}\n")
        f.write(f"# lanes: {','.join(lane_keys)}\n")

        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    total_arrivals = {k: len(seen_track_lane[k]) for k in lane_keys}
    print(f"[*] Cache Complete: Saved {len(records)} frames to {output_csv}")
    print(f"    - Unique arrivals tracked: {total_arrivals} (Total: {sum(total_arrivals.values())})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="clips/clip.mp4", help="Video clip path")
    parser.add_argument("--output", default="counts.csv", help="Output cached CSV path")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=960)
    args = parser.parse_args()

    cache_detections(args.input, args.output, conf=args.conf, imgsz=args.imgsz)
