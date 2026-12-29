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

from monitor import QUIET, PresenceMonitor
from phone import PhoneDetector

FROZEN_AFTER = 3    # seconds of identical frames before the camera counts as frozen
FACE_GRACE = 1      # seconds a missed face or phone is remembered
LOG_FILE = Path("logs") / "events.csv"
SPEAK = "import sys, pyttsx3; e = pyttsx3.init(); e.say(sys.argv[1]); e.runAndWait()"
COLORS = {"PRESENT": (0, 180, 0), "CHECKING": (0, 165, 255)}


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


def main():
    name = input("Enter your name: ").strip() or "Participant"
    camera = cv2.VideoCapture(0)
    mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
    detector = PhoneDetector()
    monitor = PresenceMonitor(name, time.monotonic())
    previous = None
    last_new_frame = time.monotonic()
    last_face = float("-inf")
    last_phone = float("-inf")

    try:
        while True:
            ok, frame = camera.read()
            points = None
            if ok:
                frame = cv2.flip(frame, 1)   # mirror, so left means your left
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
                    size = (frame.shape[1], frame.shape[0])
                    points = np.array([(m.x, m.y) for m in
                                       result.multi_face_landmarks[0].landmark[:468]]) * size
                    if detector.contains(rgb, points[1]):
                        last_phone = time.monotonic()

            now = time.monotonic()
            if points is not None:
                last_face = now
            face_found = now - last_face < FACE_GRACE
            finished, alert = monitor.update(now, ok, face_found, points,
                                            now - last_phone < FACE_GRACE)
            if finished:
                log_event(name, *finished)
            if alert:
                print(alert)
                speak(alert)

            color = COLORS.get(monitor.state, (0, 0, 255))
            cv2.putText(frame, f"{name}: {monitor.state}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            if monitor.state in ("CHECKING", "UNVERIFIED"):
                cv2.putText(frame, monitor.liveness.prompt, (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(frame, f"depth {monitor.liveness.depth:.3f}", (20, 115),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
            cv2.imshow("PresenceGuard (press q to quit)", frame)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                break
    finally:
        if monitor.state not in QUIET:
            log_event(name, monitor.state, time.monotonic() - monitor.since)
        camera.release()
        cv2.destroyAllWindows()
        mesh.close()
        detector.close()


if __name__ == "__main__":
    main()
