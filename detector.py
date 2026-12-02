"""
YOLOv8 vehicle detector for SignalSync.
"""
import os
import numpy as np

# Ensure ultralytics settings write to writable temp folder in sandbox/mac
if "YOLO_CONFIG_DIR" not in os.environ:
    os.environ["YOLO_CONFIG_DIR"] = "/tmp/Ultralytics"

from ultralytics import YOLO

# COCO vehicle classes: car (2), motorcycle (3), bus (5), truck (7)
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class VehicleDetector:
    def __init__(self, model_name: str = "yolov8n.pt", conf: float = 0.25, imgsz: int = 960):
        self.conf = conf
        self.imgsz = imgsz
        self.model = YOLO(model_name)

    def detect(self, frame: np.ndarray) -> list:
        """
        Runs inference on a video frame and returns detected vehicles.
        
        Returns:
            list of dict: [
                {
                    "class_id": int,
                    "class_name": str,
                    "confidence": float,
                    "box": (x1, y1, x2, y2),
                    "centroid": (cx, cy)
                }, ...
            ]
        """
        results = self.model.predict(
            frame,
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False
        )[0]

        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in VEHICLE_CLASSES:
                continue

            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            detections.append({
                "class_id": cls_id,
                "class_name": VEHICLE_CLASSES[cls_id],
                "confidence": conf,
                "box": (int(x1), int(y1), int(x2), int(y2)),
                "centroid": (cx, cy),
            })

        return detections
