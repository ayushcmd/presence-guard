"""PresenceGuard: webcam presence monitor. Press q to quit."""
import csv
import subprocess
import sys
import time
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


def main():
    name = input("Enter your name: ").strip() or "Participant"
    camera = cv2.VideoCapture(0)
    mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
    monitor = PresenceMonitor(name, time.monotonic())
    previous = None
    last_new_frame = time.monotonic()
    last_face = float("-inf")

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
                result = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if result.multi_face_landmarks:
                    face = result.multi_face_landmarks[0]
                    ear = read_ear(face, frame.shape[1], frame.shape[0])

            now = time.monotonic()
            if face is not None:
                last_face = now
            face_found = now - last_face < FACE_GRACE
            finished, alert = monitor.update(now, ok, face_found, ear)
            if finished:
                log_event(name, *finished)
            if alert:
                print(alert)
                speak(alert)

            color = (0, 180, 0) if monitor.state == "PRESENT" else (0, 0, 255)
            cv2.putText(frame, f"{name}: {monitor.state}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.imshow("PresenceGuard (press q to quit)", frame)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                break
    finally:
        if monitor.state != "PRESENT":
            log_event(name, monitor.state, time.monotonic() - monitor.since)
        camera.release()
        cv2.destroyAllWindows()
        mesh.close()


if __name__ == "__main__":
    main()