"""
Lane definitions and geometric assignment for SignalSync.
Supports dynamic per-clip JSON configs with default fallbacks.
"""
import json
import os
from typing import Dict, Optional, Tuple

# Default lane zones for clip.mp4 (720x1280 frame)
LANES = {
    "lane1": (150, 550, 330, 1280),
    "lane2": (330, 550, 510, 1280),
    "lane3": (510, 550, 720, 1280),
}

LANE_COLORS = {
    "lane1": (66, 135, 245),  # BGR: coral/orange
    "lane2": (66, 245, 143),  # BGR: bright lime
    "lane3": (245, 173, 66),  # BGR: sky blue
}

LANE_HEX_COLORS = {
    "lane1": "#f58742",
    "lane2": "#8ff542",
    "lane3": "#42adf5",
}

# Distinct palette generator for arbitrary lane names
DYNAMIC_PALETTE_HEX = ["#f58742", "#8ff542", "#42adf5", "#f43f5e", "#a855f7", "#eab308"]


def load_clip_config(clip_path_or_name: str) -> dict:
    """
    Looks for matching .json config file for a given video file.
    e.g. 'clips/clip.mp4' -> 'clips/clip.json', or 'clip.mp4' -> 'clips/clip.json'.
    """
    base = os.path.splitext(clip_path_or_name)[0]
    json_path = base + ".json"
    
    # Also check inside clips/ if only filename was given
    if not os.path.exists(json_path):
        fname = os.path.basename(base) + ".json"
        clips_json = os.path.join("clips", fname)
        if os.path.exists(clips_json):
            json_path = clips_json

    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            data = json.load(f)
            # Convert lane coordinates lists to tuples
            lanes = {k: tuple(v) for k, v in data.get("lanes", {}).items()}
            hex_colors = data.get("lane_colors", {})
            
            # Generate BGR colors matching hex
            bgr_colors = {}
            for idx, (k, h) in enumerate(hex_colors.items()):
                h_clean = h.lstrip("#")
                if len(h_clean) == 6:
                    r, g, b = int(h_clean[0:2], 16), int(h_clean[2:4], 16), int(h_clean[4:6], 16)
                    bgr_colors[k] = (b, g, r)
                else:
                    bgr_colors[k] = (255, 255, 255)

            return {
                "lanes": lanes if lanes else LANES,
                "lane_colors": bgr_colors if bgr_colors else LANE_COLORS,
                "lane_hex_colors": hex_colors if hex_colors else LANE_HEX_COLORS,
                "timings": data.get("timings", {}),
                "fps": data.get("fps"),
                "config_path": json_path,
            }

    return {
        "lanes": LANES,
        "lane_colors": LANE_COLORS,
        "lane_hex_colors": LANE_HEX_COLORS,
        "timings": {},
        "fps": None,
        "config_path": None,
    }


def point_in_rect(x: float, y: float, rect: tuple) -> bool:
    """Checks if point (x, y) is inside bounding box (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def assign_lane(cx: float, cy: float, lanes: Optional[Dict[str, tuple]] = None) -> Optional[str]:
    """Assigns centroid (cx, cy) to a lane key, or None if outside all lanes."""
    active_lanes = lanes if lanes is not None else LANES
    for name, rect in active_lanes.items():
        if point_in_rect(cx, cy, rect):
            return name
    return None
