"""Finds mobile phones with a pre-trained EfficientDet-Lite0 model."""
import urllib.request
from pathlib import Path

import mediapipe as mp

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/object_detector/"
             "efficientdet_lite0/int8/1/efficientdet_lite0.tflite")
MODEL_FILE = Path(__file__).parent / "efficientdet_lite0.tflite"


class PhoneDetector:
    def __init__(self):
        if not MODEL_FILE.exists():
            print("Downloading the phone detection model (first run only)...")
            partial = MODEL_FILE.with_suffix(".part")
            urllib.request.urlretrieve(MODEL_URL, partial)
            partial.replace(MODEL_FILE)
        options = mp.tasks.vision.ObjectDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL_FILE.read_bytes()),
            category_allowlist=["cell phone"], score_threshold=0.25)
        self.detector = mp.tasks.vision.ObjectDetector.create_from_options(options)

    def contains(self, rgb, point):
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        x, y = point
        return any(b.origin_x <= x <= b.origin_x + b.width
                   and b.origin_y <= y <= b.origin_y + b.height
                   for b in (d.bounding_box for d in self.detector.detect(image).detections))

    def close(self):
        self.detector.close()
