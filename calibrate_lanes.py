"""
Click-to-calibrate helper for lane zones in SignalSync.
Opens the first frame of your video and lets you click two corners (top-left, then bottom-right)
for each lane approach, and saves the result directly to a JSON config for the dashboard.

Usage:
    python3 calibrate_lanes.py --input clips/clip1.mp4
    python3 calibrate_lanes.py --input clips/clip1.mp4 --lanes north,south,east,west
"""
import argparse
import json
import os
import cv2

DEFAULT_ORDER = ["north", "south", "west", "east"]
DEFAULT_HEX = ["#f58742", "#8ff542", "#42adf5", "#f43f5e", "#a855f7", "#eab308"]


def main(input_path: str, output_path: str = None, lane_names: list = None):
    if not os.path.exists(input_path):
        raise SystemExit(f"Could not find video: {input_path}")

    if not lane_names:
        lane_names = DEFAULT_ORDER

    cap = cv2.VideoCapture(input_path)
    ok, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if not ok:
        raise SystemExit(f"Could not read frame from: {input_path}")

    if not output_path:
        base = os.path.splitext(input_path)[0]
        output_path = base + ".json"

    points = []
    current_lane_idx = 0

    def on_click(event, x, y, flags, param):
        nonlocal current_lane_idx
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            is_br = (len(points) % 2 == 0)
            lane_name = lane_names[(len(points) - 1) // 2]
            corner = "Bottom-Right" if is_br else "Top-Left"
            print(f"[{lane_name}] Clicked {corner}: ({x}, {y})")

    window_title = f"Calibrate {os.path.basename(input_path)} - Click TL then BR for each lane (q to finish)"
    cv2.namedWindow(window_title)
    cv2.setMouseCallback(window_title, on_click)

    max_points = len(lane_names) * 2

    print(f"\n[*] Calibrating {len(lane_names)} lanes for '{input_path}'...")
    print(f"    Target Order: {', '.join(lane_names)}")
    print("    Instructions: Click TOP-LEFT corner, then BOTTOM-RIGHT corner for each lane.")
    print("    Press 'q' when finished.\n")

    while True:
        display = frame.copy()

        # Draw already completed boxes
        for i in range(len(points) // 2):
            p1 = points[i * 2]
            p2 = points[i * 2 + 1]
            x1, y1 = min(p1[0], p2[0]), min(p1[1], p2[1])
            x2, y2 = max(p1[0], p2[0]), max(p1[1], p2[1])
            name = lane_names[i]
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display, name, (x1 + 6, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Draw uncompleted first point
        if len(points) % 2 == 1:
            cv2.circle(display, points[-1], 5, (0, 0, 255), -1)
            active_lane = lane_names[len(points) // 2]
            cv2.putText(display, f"Click Bottom-Right for: {active_lane}", (16, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            if len(points) < max_points:
                active_lane = lane_names[len(points) // 2]
                cv2.putText(display, f"Click Top-Left for: {active_lane}", (16, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow(window_title, display)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q") or len(points) >= max_points:
            break

    cv2.destroyAllWindows()

    # Build lanes dictionary
    lanes_dict = {}
    colors_dict = {}
    for i in range(len(points) // 2):
        name = lane_names[i]
        p1 = points[i * 2]
        p2 = points[i * 2 + 1]
        x1, y1 = min(p1[0], p2[0]), min(p1[1], p2[1])
        x2, y2 = max(p1[0], p2[0]), max(p1[1], p2[1])
        lanes_dict[name] = [x1, y1, x2, y2]
        colors_dict[name] = DEFAULT_HEX[i % len(DEFAULT_HEX)]

    if not lanes_dict:
        print("[!] No points clicked. Calibration aborted.")
        return

    # Derive sensible timings based on clip duration & lane count
    duration = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 300) / fps
    if duration >= 40.0:
        min_g, max_g, amb = 5.0, 15.0, 2.0
    else:
        min_g, max_g, amb = 3.0, 7.0, 1.0

    payload = {
        "clip_name": os.path.basename(input_path),
        "fps": round(fps, 1),
        "width": w,
        "height": h,
        "lanes": lanes_dict,
        "lane_colors": colors_dict,
        "timings": {
            "min_green": min_g,
            "max_green": max_g,
            "amber_time": amb,
            "switch_margin": 1.2
        }
    }

    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n[+] Calibration successfully saved to: {output_path}")
    print(f"    - Defined Lanes: {list(lanes_dict.keys())}")
    print(f"    - Timings: MinGreen={min_g}s, MaxGreen={max_g}s, Amber={amb}s")
    print(f"    - Refresh your browser at http://127.0.0.1:5001 to run this clip!\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SignalSync Click-to-Calibrate Lane Utility")
    parser.add_argument("--input", required=True, help="Path to video clip (e.g. clips/clip1.mp4)")
    parser.add_argument("--output", default=None, help="Path to output JSON config")
    parser.add_argument("--lanes", default=None, help="Comma-separated lane names (e.g. north,south,west,east)")
    args = parser.parse_args()

    lane_list = [l.strip() for l in args.lanes.split(",")] if args.lanes else None
    main(args.input, args.output, lane_list)
