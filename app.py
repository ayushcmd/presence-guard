"""PresenceGuard: webcam presence monitor. Press q to quit."""
import csv
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from monitor import PresenceMonitor, eye_aspect_ratio

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
FROZEN_AFTER = 3    # seconds of identical frames before the camera counts as frozen
FACE_GRACE = 1      # seconds a missed face is ignored
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/object_detector/"
             "efficientdet_lite0/int8/1/efficientdet_lite0.tflite")
MODEL_FILE = Path(__file__).parent / "efficientdet_lite0.tflite"
LOG_FILE = Path("logs") / "events.csv"
SPEAK = "import sys, pyttsx3; e = pyttsx3.init(); e.say(sys.argv[1]); e.runAndWait()"


def speak(text):
    # A separate process keeps the video running while the voice plays.
    subprocess.Popen([sys.executable, "-c", SPEAK, text])


def log_event(name, state, seconds):
    LOG_FILE.parent.mkdir(exist_ok=True)
    is_new = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["ended_at", "name", "event", "seconds"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"),
                         name, state, round(seconds, 1)])


def read_ear(face, width, height):
    def points(ids):
        return [(face.landmark[i].x * width, face.landmark[i].y * height) for i in ids]
    return (eye_aspect_ratio(points(LEFT_EYE)) + eye_aspect_ratio(points(RIGHT_EYE))) / 2


def load_phone_detector():
    if not MODEL_FILE.exists():
        print("Downloading the phone detection model (first run only)...")
        partial = MODEL_FILE.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, partial)
        partial.replace(MODEL_FILE)
    options = mp.tasks.vision.ObjectDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL_FILE.read_bytes()),
        category_allowlist=["cell phone"], score_threshold=0.3)
    return mp.tasks.vision.ObjectDetector.create_from_options(options)


def face_on_phone(detector, rgb, face):
    """True if the nose tip lies inside a detected phone."""
    nose = face.landmark[1]
    x, y = nose.x * rgb.shape[1], nose.y * rgb.shape[0]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    for found in detector.detect(image).detections:
        box = found.bounding_box
        if (box.origin_x <= x <= box.origin_x + box.width
                and box.origin_y <= y <= box.origin_y + box.height):
            return True
    return False


def main():
    name = input("Enter your name: ").strip() or "Participant"
    camera = cv2.VideoCapture(0)
    mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
    detector = load_phone_detector()
    monitor = PresenceMonitor(name, time.monotonic())
    previous = None
    last_new_frame = time.monotonic()
    last_face = float("-inf")
    last_phone = float("-inf")

    try:
        while True:
            ok, frame = camera.read()
            face, ear = None, None
            if ok:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                dark = gray.mean() < 15
                # Webcams often repeat a frame, so only a long repeat counts.
                if previous is None or not np.array_equal(gray, previous):
                    last_new_frame = time.monotonic()
                frozen = time.monotonic() - last_new_frame >= FROZEN_AFTER
                previous = gray
                ok = not (dark or frozen)
            else:
                frame = np.zeros((480, 640, 3), np.uint8)
            if ok:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = mesh.process(rgb)
                if result.multi_face_landmarks:
                    face = result.multi_face_landmarks[0]
                    ear = read_ear(face, frame.shape[1], frame.shape[0])
                    if face_on_phone(detector, rgb, face):
                        last_phone = time.monotonic()

            now = time.monotonic()
            if face is not None:
                last_face = now
            face_found = now - last_face < FACE_GRACE
            finished, alert = monitor.update(now, ok, face_found, ear,
                                            now - last_phone < FACE_GRACE)
            if finished:
                log_event(name, *finished)
            if alert:
                print(alert)
                speak(alert)

            color = {"PRESENT": (0, 180, 0),
                     "CHECKING": (0, 165, 255)}.get(monitor.state, (0, 0, 255))
            cv2.putText(frame, f"{name}: {monitor.state}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.imshow("PresenceGuard (press q to quit)", frame)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                break
    finally:
        if monitor.state not in ("PRESENT", "CHECKING"):
            log_event(name, monitor.state, time.monotonic() - monitor.since)
        camera.release()
        cv2.destroyAllWindows()
        mesh.close()
        detector.close()


if __name__ == "__main__":
    main()