"""
Flask REST API, Process Controller, and Dashboard Server for SignalSync.
Binds strictly to 127.0.0.1 and manages main.py subprocess execution with run_id isolation.
"""
import argparse
import datetime
import os
import subprocess
import sys
from typing import Optional
from flask import Flask, jsonify, render_template, request, send_file
from db import DatabaseManager
from lanes import load_clip_config, LANE_HEX_COLORS

app = Flask(__name__)
db_manager = DatabaseManager("signalsync.db")

# In-memory subprocess manager
active_process: Optional[subprocess.Popen] = None
active_run_id: Optional[str] = None
active_clip_name: Optional[str] = None
active_log_file = None
run_status = "idle"  # idle | running | finished | error


def get_available_clips() -> list:
    """Scans clips/ directory safely and returns list of clips with calibration status."""
    clips_dir = "clips"
    if not os.path.exists(clips_dir):
        return []

    results = []
    # Only allow safe basenames without path traversal
    for fname in sorted(os.listdir(clips_dir)):
        if fname.lower().endswith(".mp4"):
            base = os.path.splitext(fname)[0]
            json_path = os.path.join(clips_dir, f"{base}.json")
            calibrated = os.path.exists(json_path)
            lane_count = 0
            if calibrated:
                try:
                    cfg = load_clip_config(os.path.join(clips_dir, fname))
                    lane_count = len(cfg.get("lanes", {}))
                except Exception:
                    calibrated = False

            results.append({
                "name": fname,
                "calibrated": calibrated,
                "lanes_count": lane_count,
            })
    return results


@app.route("/")
def index():
    """Serves the main monitoring dashboard."""
    return render_template("index.html")


@app.route("/video")
def video_stream():
    """Serves the annotated demo video."""
    video_path = "annotated_output.mp4"
    if os.path.exists(video_path):
        return send_file(video_path, mimetype="video/mp4")
    return "Video not found", 404


@app.route("/api/clips")
def api_clips():
    """Returns scanned list of clips in clips/ directory."""
    return jsonify(get_available_clips())


@app.route("/api/run/status")
def api_run_status():
    """Checks the health and state of the active video processing subprocess."""
    global active_process, active_run_id, run_status, active_log_file

    if active_process is not None:
        poll_res = active_process.poll()
        if poll_res is None:
            run_status = "running"
        else:
            if poll_res == 0:
                run_status = "finished"
            else:
                run_status = "error"
            if active_log_file:
                active_log_file.close()
                active_log_file = None
            active_process = None

    # Read last few lines of log if available
    recent_log = ""
    if active_run_id:
        log_path = os.path.join("logs", f"{active_run_id}.log")
        if os.path.exists(log_path):
            try:
                with open(log_path, "r") as f:
                    lines = f.readlines()
                    recent_log = "".join(lines[-15:])
            except Exception:
                pass

    return jsonify({
        "status": run_status,
        "run_id": active_run_id,
        "clip": active_clip_name,
        "log_tail": recent_log
    })


@app.route("/api/run/start", methods=["POST"])
def api_run_start():
    """
    Launches main.py in a separate process with strict security validation.
    No shell=True, strictly validates clip against scanned directory.
    """
    global active_process, active_run_id, active_clip_name, run_status, active_log_file

    if active_process is not None and active_process.poll() is None:
        return jsonify({"error": "A run is already in progress. Stop it before starting a new run."}), 400

    data = request.get_json() or {}
    clip_name = data.get("clip")
    if not clip_name:
        return jsonify({"error": "Clip name must be provided"}), 400

    # Strict security validation: clip must exist in scanned clips list
    available = get_available_clips()
    matched = next((c for c in available if c["name"] == clip_name), None)
    if not matched:
        return jsonify({"error": f"Invalid clip name '{clip_name}'. Path traversal rejected."}), 403

    if not matched["calibrated"]:
        return jsonify({"error": f"Clip '{clip_name}' has not been calibrated with a matching JSON config."}), 400

    clip_full_path = os.path.join("clips", clip_name)
    run_id = f"run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs("logs", exist_ok=True)
    log_path = os.path.join("logs", f"{run_id}.log")

    active_log_file = open(log_path, "w")
    # Launch main.py safely with list arguments (NO shell=True)
    cmd = [
        sys.executable,
        "main.py",
        "--input", clip_full_path,
        "--run-id", run_id,
        "--realtime"
    ]

    try:
        active_process = subprocess.Popen(
            cmd,
            stdout=active_log_file,
            stderr=subprocess.STDOUT,
            cwd=os.getcwd()
        )
        active_run_id = run_id
        active_clip_name = clip_name
        run_status = "running"
        return jsonify({
            "status": "started",
            "run_id": run_id,
            "clip": clip_name
        })
    except Exception as exc:
        run_status = "error"
        if active_log_file:
            active_log_file.close()
            active_log_file = None
        return jsonify({"error": str(exc)}), 500


@app.route("/api/run/stop", methods=["POST"])
def api_run_stop():
    """Gracefully terminates active processing run."""
    global active_process, active_run_id, run_status, active_log_file

    if active_process is not None and active_process.poll() is None:
        try:
            active_process.terminate()
            active_process.wait(timeout=2.0)
        except Exception:
            active_process.kill()

        if active_log_file:
            active_log_file.close()
            active_log_file = None

        if active_run_id:
            db_manager.complete_run(active_run_id, "stopped")

        active_process = None
        run_status = "idle"
        return jsonify({"status": "stopped", "run_id": active_run_id})

    run_status = "idle"
    return jsonify({"status": "idle", "message": "No active run to stop"})


@app.route("/api/status")
def get_status():
    """
    Returns latest live_status record for the active/latest run.
    """
    status = db_manager.get_live_status()
    if not status:
        return jsonify({
            "status": "waiting",
            "message": "No active telemetry yet. Start a run to begin processing."
        }), 200

    # Dynamic lane colors based on active clip config
    if active_clip_name:
        cfg = load_clip_config(os.path.join("clips", active_clip_name))
        status["lane_colors"] = cfg.get("lane_hex_colors", LANE_HEX_COLORS)
    else:
        status["lane_colors"] = LANE_HEX_COLORS

    return jsonify(status)


@app.route("/api/history")
def get_history():
    """Returns recent lane_log records for the active run."""
    limit = request.args.get("limit", default=200, type=int)
    run_id = request.args.get("run_id", default=active_run_id, type=str)
    history = db_manager.get_recent_history(run_id=run_id, limit=limit)
    return jsonify(history)


@app.route("/api/events")
def get_events():
    """Returns recent signal state transition events for active run."""
    limit = request.args.get("limit", default=20, type=int)
    run_id = request.args.get("run_id", default=active_run_id, type=str)
    events = db_manager.get_recent_events(run_id=run_id, limit=limit)
    return jsonify(events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5001, help="Port to serve Flask app")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    args = parser.parse_args()

    print(f"[*] Starting SignalSync Dashboard API on http://{args.host}:{args.port}")
    # Bound strictly to 127.0.0.1 for security
    app.run(host="127.0.0.1", port=args.port, debug=False)
