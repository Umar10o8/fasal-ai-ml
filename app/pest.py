"""
Rice pest detector: YOLOv8 Large (Ultralytics), 27 classes, trained at 1280 px.

Finds every insect in the photo, so one photo can hold several pests and several
of each. Training results: training/rice_pest/.
"""

import os
import threading
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "models" / "rice_pest_yolov8l.pt"

# Trained at 1280. A smaller size is faster on a CPU but misses small insects.
IMG_SIZE = int(os.getenv("PEST_IMG_SIZE", "1280"))
CONFIDENCE = float(os.getenv("PEST_CONF_THRESHOLD", "0.25"))
IOU = float(os.getenv("PEST_IOU_THRESHOLD", "0.45"))
MAX_DETECTIONS = int(os.getenv("PEST_MAX_DET", "100"))


class PestModel:
    def __init__(self):
        # Ultralytics otherwise pip-installs optional packages while the service is running.
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO  # imported here so the service still starts without the vision packages

        self._model = YOLO(str(MODEL_PATH))
        self.classes = [self._model.names[i] for i in sorted(self._model.names)]
        self._lock = threading.Lock()

    def predict(self, image):
        """
        `image` is an RGB PIL image. Returns every detection, most confident first,
        with its box as fractions of the photo's width and height, and a count per pest.
        """
        with self._lock:
            result = self._model.predict(
                image,
                imgsz=IMG_SIZE,
                conf=CONFIDENCE,
                iou=IOU,
                max_det=MAX_DETECTIONS,
                # One name per insect: without this the same insect can come back under two species.
                agnostic_nms=True,
                device="cpu",
                verbose=False,
            )[0]

        detections = []
        boxes = result.boxes
        for cls, conf, xyxyn in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.tolist()):
            detections.append(
                {
                    "pest": self._model.names[int(cls)],
                    "confidence": round(float(conf), 4),
                    "box": [round(min(max(float(v), 0.0), 1.0), 4) for v in xyxyn],  # x1, y1, x2, y2
                }
            )
        detections.sort(key=lambda d: d["confidence"], reverse=True)

        summary = {}
        for d in detections:
            row = summary.setdefault(d["pest"], {"pest": d["pest"], "count": 0, "max_confidence": 0.0})
            row["count"] += 1
            row["max_confidence"] = max(row["max_confidence"], d["confidence"])

        return {
            "count": len(detections),
            "detections": detections,
            "summary": sorted(summary.values(), key=lambda r: (r["count"], r["max_confidence"]), reverse=True),
            "image": {"width": image.width, "height": image.height},
        }
