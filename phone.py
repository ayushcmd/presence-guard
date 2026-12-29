"""Finds mobile phones with a pre-trained EfficientDet-Lite0 model."""
import urllib.request
from pathlib import Path

import mediapipe as mp

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/object_detector/"
             "efficientdet_lite0/int8/1/efficientdet_lite0.tflite")
MODEL_FILE = Path(__file__).parent / "efficientdet_lite0.tflite"
SCORE_THRESHOLD = 0.45   # high enough to avoid false resets on shadows/objects


class PhoneDetector:
    def __init__(self, score_threshold=SCORE_THRESHOLD):
        if not MODEL_FILE.exists():
            print("Downloading the phone detection model (first run only)...")
            partial = MODEL_FILE.with_suffix(".part")
            urllib.request.urlretrieve(MODEL_URL, partial)
            partial.replace(MODEL_FILE)
        options = mp.tasks.vision.ObjectDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL_FILE.read_bytes()),
            category_allowlist=["cell phone"], score_threshold=score_threshold)
        self.detector = mp.tasks.vision.ObjectDetector.create_from_options(options)

    def detect(self, rgb, point):
        """Return (x1, y1, x2, y2) of a phone box containing point, or None."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        x, y = point
        for detection in self.detector.detect(image).detections:
            b = detection.bounding_box
            x1, y1 = b.origin_x, b.origin_y
            x2, y2 = x1 + b.width, y1 + b.height
            if x1 <= x <= x2 and y1 <= y <= y2:
                return (x1, y1, x2, y2)
        return None

    def contains(self, rgb, point):
        return self.detect(rgb, point) is not None

    def close(self):
        self.detector.close()
