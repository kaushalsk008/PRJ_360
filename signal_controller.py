"""
Signal state machine for SignalSync with Anti-Starvation Bounded Wait (Option B).
Controls phase transitions (GREEN -> AMBER -> GREEN) using frame-count comparisons.
"""
from collections import deque
from typing import Dict, List, Optional, Tuple

# Scaled timings for demo clip (10.3s total duration)
MIN_GREEN = 3.0       # Minimum seconds a lane must hold green
MAX_GREEN = 7.0       # Maximum seconds a lane can hold green before forced switch
AMBER_TIME = 1.0      # Amber clearance duration in seconds
SWITCH_MARGIN = 1.2   # Candidate lane score must be >= current score * 1.2 (20% higher)
SMOOTH_WINDOW = 15    # Rolling window (frames) to smooth count jitter


class SignalController:
    def __init__(
        self,
        lanes: List[str],
        fps: float = 30.0,
        min_green: float = MIN_GREEN,
        max_green: float = MAX_GREEN,
        amber_time: float = AMBER_TIME,
        switch_margin: float = SWITCH_MARGIN,
        smooth_window: int = SMOOTH_WINDOW,
        w_count: float = 1.0,
        w_wait: float = 0.5,
        max_wait: Optional[float] = None,
    ):
        self.lanes = lanes
        self.fps = fps
        self.min_green = min_green
        self.max_green = max_green
        self.amber_time = amber_time
        self.switch_margin = switch_margin
        self.smooth_window = smooth_window
        self.w_count = w_count
        self.w_wait = w_wait

        # Option B: Config-derived anti-starvation cap (one full cycle of competing lanes + min_green)
        if max_wait is not None:
            self.max_wait = max_wait
        else:
            n_competing = max(1, len(lanes) - 1)
            self.max_wait = round(n_competing * (max_green + amber_time) + min_green, 1)

        # Discrete frame thresholds (avoids float comparison & precision drift)
        self.min_green_frames = int(round(min_green * fps))
        self.max_green_frames = int(round(max_green * fps))
        self.amber_frames = int(round(amber_time * fps))

        # State tracking: "GREEN" or "AMBER"
        self.state = "GREEN"
        self.current_green = lanes[0] if lanes else "lane1"
        self.next_green: Optional[str] = None
        self.state_start_frame = 0

        # Accumulated wait time per lane (in simulated seconds)
        self.waiting_time: Dict[str, float] = {lane: 0.0 for lane in lanes}

        # Rolling count history for smoothing YOLO detection jitter
        self.count_history: Dict[str, deque] = {
            lane: deque(maxlen=smooth_window) for lane in lanes
        }

        # Last calculated metrics
        self.raw_counts: Dict[str, int] = {lane: 0 for lane in lanes}
        self.smoothed_counts: Dict[str, float] = {lane: 0.0 for lane in lanes}
        self.scores: Dict[str, float] = {lane: 0.0 for lane in lanes}

    def update(
        self,
        frame_idx: int,
        raw_counts: Dict[str, int]
    ) -> Tuple[str, str, Optional[str], float, Optional[str], Optional[str]]:
        """
        Updates controller state for one video frame using integer frame counters.
        
        Args:
            frame_idx: Current 1-indexed video frame number
            raw_counts: Vehicle count detected in each lane for this frame
            
        Returns:
            (state, current_green_lane, next_green_lane, time_left_in_state, transition_event_reason, event_lane)
        """
        dt = 1.0 / self.fps
        self.raw_counts = raw_counts

        # 1. Update rolling counts & compute smoothed averages
        for lane in self.lanes:
            self.count_history[lane].append(raw_counts.get(lane, 0))
            self.smoothed_counts[lane] = round(
                sum(self.count_history[lane]) / len(self.count_history[lane]), 1
            )

        # 2. Accumulate wait times: ONLY for lanes that currently do NOT have green
        for lane in self.lanes:
            if self.state == "GREEN" and lane == self.current_green:
                self.waiting_time[lane] = 0.0
            else:
                self.waiting_time[lane] += dt

        # 3. Calculate priority scores using smoothed counts and accrued wait times
        for lane in self.lanes:
            self.scores[lane] = round(
                self.smoothed_counts[lane] * self.w_count + self.waiting_time[lane] * self.w_wait,
                2
            )

        frames_in_state = frame_idx - self.state_start_frame
        event_reason: Optional[str] = None
        event_lane: Optional[str] = None

        # 4. State Machine Transition Logic
        if self.state == "GREEN":
            frames_left = max(0, self.max_green_frames - frames_in_state)
            time_left = round(frames_left / self.fps, 1)

            competing_lanes = [l for l in self.lanes if l != self.current_green]
            if competing_lanes and frames_in_state >= self.min_green_frames:
                # Rule 1 (Option B Anti-Starvation): Check for lanes exceeding MAX_WAIT with waiting vehicles
                starved_lanes = [
                    l for l in competing_lanes
                    if self.waiting_time[l] >= self.max_wait and self.smoothed_counts[l] > 0.5
                ]

                if starved_lanes:
                    # Break ties by longest wait
                    target_lane = max(starved_lanes, key=lambda l: self.waiting_time[l])
                    self.state = "AMBER"
                    self.next_green = target_lane
                    self.state_start_frame = frame_idx
                    time_left = self.amber_time
                    event_lane = f"{self.current_green} → {target_lane}"
                    event_reason = (
                        f"MAX_WAIT exceeded: {target_lane} (wait {self.waiting_time[target_lane]:.1f}s >= "
                        f"{self.max_wait:.1f}s, queue {self.smoothed_counts[target_lane]:.1f}) -> Switch"
                    )

                # Rule 2: Forced switch at MAX_GREEN frame limit
                elif frames_in_state >= self.max_green_frames:
                    # Filter for non-empty candidate if possible
                    non_empty_lanes = [l for l in competing_lanes if self.smoothed_counts[l] > 0.5]
                    pool = non_empty_lanes if non_empty_lanes else competing_lanes
                    best_candidate = max(pool, key=lambda l: self.scores[l])

                    self.state = "AMBER"
                    self.next_green = best_candidate
                    self.state_start_frame = frame_idx
                    time_left = self.amber_time
                    event_lane = f"{self.current_green} → {best_candidate}"
                    event_reason = f"MAX_GREEN reached ({self.max_green}s) -> Switch to {best_candidate}"

                # Rule 3: Interruption by competing lane with score advantage after MIN_GREEN
                else:
                    best_candidate = max(competing_lanes, key=lambda l: self.scores[l])
                    curr_score = self.scores[self.current_green]
                    cand_score = self.scores[best_candidate]

                    if cand_score > (curr_score * self.switch_margin) and self.smoothed_counts[best_candidate] > 0.5:
                        self.state = "AMBER"
                        self.next_green = best_candidate
                        self.state_start_frame = frame_idx
                        time_left = self.amber_time
                        event_lane = f"{self.current_green} → {best_candidate}"
                        event_reason = (
                            f"Score advantage: {best_candidate} ({cand_score:.1f}) > "
                            f"{self.current_green} ({curr_score:.1f}) * {self.switch_margin} -> Switch"
                        )

        elif self.state == "AMBER":
            frames_left = max(0, self.amber_frames - frames_in_state)
            time_left = round(frames_left / self.fps, 1)

            # Check transition from AMBER to next GREEN
            if frames_in_state >= self.amber_frames:
                self.state = "GREEN"
                self.current_green = self.next_green or self.lanes[0]
                event_lane = self.current_green
                self.next_green = None
                self.state_start_frame = frame_idx
                self.waiting_time[self.current_green] = 0.0
                time_left = self.max_green
                event_reason = f"AMBER complete -> GREEN for {self.current_green}"

        return self.state, self.current_green, self.next_green, time_left, event_reason, event_lane

    def get_per_lane_payload(self) -> Dict[str, dict]:
        """Returns per-lane dictionary with raw count, smoothed count, wait time, max_wait, and score."""
        payload = {}
        for lane in self.lanes:
            payload[lane] = {
                "raw_count": self.raw_counts.get(lane, 0),
                "smoothed_count": self.smoothed_counts.get(lane, 0.0),
                "wait_time": round(self.waiting_time.get(lane, 0.0), 1),
                "max_wait": self.max_wait,
                "score": self.scores.get(lane, 0.0)
            }
        return payload
