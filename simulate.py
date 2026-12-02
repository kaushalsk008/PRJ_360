"""
SignalSync Simulation & Evaluation Suite (Phase 6).

Replays cached vehicle counts and arrivals through:
1. Fixed-time baseline suite (testing multiple green durations & starting lane phase offsets)
2. Adaptive SignalSync controller (imported directly from signal_controller.py)

Simulates responsive dynamic queues with fixed saturation discharge rate (1 veh / 2s),
measuring queue delay, throughput, average queue length, max wait (fairness), and switches.
"""
import argparse
import csv
import hashlib
import json
import os
from typing import Dict, List, Tuple

from lanes import load_clip_config
from signal_controller import SignalController, MIN_GREEN, MAX_GREEN, AMBER_TIME, SWITCH_MARGIN


class FixedTimeController:
    """Fixed-time round-robin signal controller."""
    def __init__(self, lanes: List[str], green_time: float, amber_time: float = 1.0, start_idx: int = 0):
        self.lanes = lanes
        self.green_time = green_time
        self.amber_time = amber_time
        self.current_idx = start_idx % len(lanes)

        self.state = "GREEN"  # GREEN or AMBER
        self.current_green = self.lanes[self.current_idx]
        self.next_green = None
        self.phase_time = 0.0
        self.switches = 0

    def update(self, dt: float) -> Tuple[str, str, float]:
        self.phase_time += dt

        if self.state == "GREEN":
            if self.phase_time >= self.green_time:
                self.state = "AMBER"
                self.next_idx = (self.current_idx + 1) % len(self.lanes)
                self.next_green = self.lanes[self.next_idx]
                self.phase_time = 0.0
                self.switches += 1
        elif self.state == "AMBER":
            if self.phase_time >= self.amber_time:
                self.state = "GREEN"
                self.current_idx = self.next_idx
                self.current_green = self.lanes[self.current_idx]
                self.next_green = None
                self.phase_time = 0.0

        return self.state, self.current_green


def run_queue_simulation(
    records: List[dict],
    controller_type: str,
    lanes: List[str],
    fps: float = 30.0,
    discharge_interval: float = 2.0,  # Saturation rate: 1 vehicle discharged every 2.0s of green
    fixed_green: float = 4.0,
    fixed_start_lane_idx: int = 0,
    min_green: float = 3.0,
    max_green: float = 7.0,
    amber_time: float = 1.0,
    switch_margin: float = 1.2
) -> dict:
    dt = 1.0 / fps

    # Setup controller
    if controller_type == "adaptive":
        controller = SignalController(
            lanes=lanes,
            fps=fps,
            min_green=min_green,
            max_green=max_green,
            amber_time=amber_time,
            switch_margin=switch_margin
        )
    else:
        controller = FixedTimeController(
            lanes=lanes,
            green_time=fixed_green,
            amber_time=amber_time,
            start_idx=fixed_start_lane_idx
        )

    # Queue state per lane
    queues = {k: 0 for k in lanes}
    green_discharge_timer = {k: 0.0 for k in lanes}

    # Metric tracking
    total_queue_delay = 0.0        # veh-sec accumulated in red/amber queues
    total_raw_proxy_delay = 0.0    # sum(raw_count in red) * dt
    total_discharged = 0           # throughput
    red_queue_samples = []         # queue length samples when red/amber
    lane_wait_tracker = {k: 0.0 for k in lanes}
    max_wait_observed = {k: 0.0 for k in lanes}
    switch_count = 0

    last_state = "GREEN"

    for row in records:
        f_idx = int(row["frame"])
        raw_counts = {k: int(row[f"{k}_count"]) for k in lanes}
        arrivals = {k: int(row.get(f"{k}_arrivals", 0)) for k in lanes}

        # 1. New vehicle arrivals join queues
        for k in lanes:
            queues[k] += arrivals[k]

        # 2. Step controller
        if controller_type == "adaptive":
            state, green_lane, next_green, time_left, reason, lane_ev = controller.update(
                frame_idx=f_idx,
                raw_counts=raw_counts
            )
            if reason:
                switch_count += 1
        else:
            state, green_lane = controller.update(dt)
            switch_count = controller.switches

        # 3. Queue Discharge & Waiting Time Accumulation
        for k in lanes:
            is_green = (state == "GREEN" and k == green_lane)

            if is_green:
                lane_wait_tracker[k] = 0.0
                green_discharge_timer[k] += dt
                # Discharge one car every discharge_interval seconds if queue > 0
                if green_discharge_timer[k] >= discharge_interval:
                    if queues[k] > 0:
                        queues[k] -= 1
                        total_discharged += 1
                    green_discharge_timer[k] = 0.0
            else:
                # In RED or AMBER: queue accumulates waiting time
                lane_wait_tracker[k] += dt
                if lane_wait_tracker[k] > max_wait_observed[k]:
                    max_wait_observed[k] = lane_wait_tracker[k]

                green_discharge_timer[k] = 0.0
                total_queue_delay += queues[k] * dt
                total_raw_proxy_delay += raw_counts[k] * dt
                red_queue_samples.append(queues[k])

    avg_red_queue = sum(red_queue_samples) / max(1, len(red_queue_samples))
    overall_max_wait = max(max_wait_observed.values())

    return {
        "controller": controller_type,
        "queue_delay_veh_sec": round(total_queue_delay, 1),
        "raw_proxy_delay_veh_sec": round(total_raw_proxy_delay, 1),
        "throughput_veh": total_discharged,
        "avg_red_queue": round(avg_red_queue, 2),
        "max_wait_sec": round(overall_max_wait, 1),
        "switches": switch_count,
    }


def load_cache(cache_csv: str = "counts.csv", clip_path: str = "clips/clip.mp4"):
    if not os.path.exists(cache_csv):
        raise FileNotFoundError(f"Cache file '{cache_csv}' not found. Run cache_detections.py first.")

    # Read metadata header
    metadata = {}
    records = []
    with open(cache_csv, "r") as f:
        for line in f:
            if line.startswith("#"):
                parts = line.strip("# \r\n").split(":", 1)
                if len(parts) == 2:
                    metadata[parts[0].strip()] = parts[1].strip()
            else:
                break

    # Cache hygiene validation
    cfg = load_clip_config(clip_path)
    lanes = cfg["lanes"]
    current_hash = hashlib.sha256(json.dumps(lanes, sort_keys=True).encode()).hexdigest()[:12]
    cached_hash = metadata.get("lane_hash")

    if cached_hash and cached_hash != current_hash:
        print(f"[!] WARNING: Cache lane hash ({cached_hash}) != Current lane hash ({current_hash})")
        print("    Lane calibration changed! Regenerating counts.csv is recommended.")

    with open(cache_csv, "r") as f:
        reader = csv.DictReader((row for row in f if not row.startswith("#")))
        for row in reader:
            records.append(row)

    fps = float(metadata.get("fps", 30.0))
    lane_keys = metadata.get("lanes", "lane1,lane2,lane3").split(",")
    return records, fps, lane_keys, metadata


def run_evaluation(cache_csv: str = "counts.csv", clip_path: str = "clips/clip.mp4"):
    records, fps, lanes, meta = load_cache(cache_csv, clip_path)
    print("=" * 80)
    print(f"SignalSync Benchmark & Comparative Evaluation (Phase 6)")
    print(f"Clip: {meta.get('clip', clip_path)} | Frames: {len(records)} ({len(records)/fps:.2f}s) | Lanes: {lanes}")
    print("=" * 80)

    # 1. Fixed-Time Baseline Suite: Don't strawman the baseline!
    # Test across multiple green durations and all starting lane offsets
    fixed_durations = [3.0, 4.0, 5.0, 6.0, 7.0]
    baseline_runs = []

    for dur in fixed_durations:
        for offset_idx, start_lane in enumerate(lanes):
            res = run_queue_simulation(
                records,
                controller_type="fixed",
                lanes=lanes,
                fps=fps,
                fixed_green=dur,
                fixed_start_lane_idx=offset_idx
            )
            res["green_duration"] = dur
            res["start_lane"] = start_lane
            baseline_runs.append(res)

    # Find best fixed baseline by minimum queue delay
    best_fixed = min(baseline_runs, key=lambda r: r["queue_delay_veh_sec"])
    worst_fixed = max(baseline_runs, key=lambda r: r["queue_delay_veh_sec"])
    avg_fixed_delay = sum(r["queue_delay_veh_sec"] for r in baseline_runs) / len(baseline_runs)
    avg_fixed_throughput = sum(r["throughput_veh"] for r in baseline_runs) / len(baseline_runs)
    avg_fixed_max_wait = sum(r["max_wait_sec"] for r in baseline_runs) / len(baseline_runs)
    avg_fixed_switches = sum(r["switches"] for r in baseline_runs) / len(baseline_runs)

    # 2. Adaptive SignalSync Evaluation (Real Shipped SignalController)
    adaptive_res = run_queue_simulation(
        records,
        controller_type="adaptive",
        lanes=lanes,
        fps=fps,
        min_green=3.0,
        max_green=7.0,
        amber_time=1.0,
        switch_margin=1.2
    )

    # 3. Print Results Table
    print("\n--- BASELINE SUITE EXPLORATION (Range of Fixed Timings & Offsets) ---")
    print(f"{'Fixed Green':<12} | {'Start Lane':<10} | {'Queue Delay (s)':<16} | {'Throughput':<11} | {'Max Wait':<9} | {'Switches':<8}")
    print("-" * 80)
    for r in baseline_runs:
        print(f"{r['green_duration']:<4.1f}s        | {r['start_lane']:<10} | {r['queue_delay_veh_sec']:<16.1f} | {r['throughput_veh']:<11} | {r['max_wait_sec']:<6.1f}s   | {r['switches']:<8}")

    print("\n" + "=" * 80)
    print("HEADLINE COMPARISON: FIXED-TIME BASELINE vs. ADAPTIVE SIGNALSYNC")
    print("=" * 80)
    print(f"{'Metric':<34} | {'Best Fixed':<12} | {'Fixed Range':<16} | {'Adaptive SignalSync':<20}")
    print("-" * 80)

    # Queue delay
    q_delay_best = f"{best_fixed['queue_delay_veh_sec']:.1f}s"
    q_delay_range = f"{best_fixed['queue_delay_veh_sec']:.1f} - {worst_fixed['queue_delay_veh_sec']:.1f}s"
    q_delay_adapt = f"{adaptive_res['queue_delay_veh_sec']:.1f}s"
    print(f"{'Queue Waiting Delay (veh-sec)':<34} | {q_delay_best:<12} | {q_delay_range:<16} | {q_delay_adapt:<20}")

    # Throughput
    tp_best = f"{best_fixed['throughput_veh']} veh"
    tp_range = f"{min(r['throughput_veh'] for r in baseline_runs)} - {max(r['throughput_veh'] for r in baseline_runs)} veh"
    tp_adapt = f"{adaptive_res['throughput_veh']} veh"
    print(f"{'Total Throughput (discharged)':<34} | {tp_best:<12} | {tp_range:<16} | {tp_adapt:<20}")

    # Average red queue length
    q_len_best = f"{best_fixed['avg_red_queue']:.2f} cars"
    q_len_range = f"{min(r['avg_red_queue'] for r in baseline_runs):.2f} - {max(r['avg_red_queue'] for r in baseline_runs):.2f}"
    q_len_adapt = f"{adaptive_res['avg_red_queue']:.2f} cars"
    print(f"{'Average Red Queue Length':<34} | {q_len_best:<12} | {q_len_range:<16} | {q_len_adapt:<20}")

    # Maximum wait time (fairness)
    wait_best = f"{best_fixed['max_wait_sec']:.1f}s"
    wait_range = f"{min(r['max_wait_sec'] for r in baseline_runs):.1f} - {max(r['max_wait_sec'] for r in baseline_runs):.1f}s"
    wait_adapt = f"{adaptive_res['max_wait_sec']:.1f}s"
    print(f"{'Maximum Delay for Any Lane':<34} | {wait_best:<12} | {wait_range:<16} | {wait_adapt:<20}")

    # Switches
    sw_best = f"{best_fixed['switches']}"
    sw_range = f"{min(r['switches'] for r in baseline_runs)} - {max(r['switches'] for r in baseline_runs)}"
    sw_adapt = f"{adaptive_res['switches']}"
    print(f"{'Signal Phase Switches':<34} | {sw_best:<12} | {sw_range:<16} | {sw_adapt:<20}")

    # Raw proxy delay
    raw_best = f"{best_fixed['raw_proxy_delay_veh_sec']:.1f}s"
    raw_range = f"{min(r['raw_proxy_delay_veh_sec'] for r in baseline_runs):.1f} - {max(r['raw_proxy_delay_veh_sec'] for r in baseline_runs):.1f}s"
    raw_adapt = f"{adaptive_res['raw_proxy_delay_veh_sec']:.1f}s"
    print(f"{'Raw Density Proxy (veh-sec)':<34} | {raw_best:<12} | {raw_range:<16} | {raw_adapt:<20}")
    print("=" * 80)

    return {
        "best_fixed": best_fixed,
        "worst_fixed": worst_fixed,
        "baseline_runs": baseline_runs,
        "adaptive": adaptive_res
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="counts.csv")
    parser.add_argument("--clip", default="clips/clip.mp4")
    args = parser.parse_args()
    run_evaluation(args.cache, args.clip)
