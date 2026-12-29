"""PresenceGuard: webcam presence monitor. Press R to retry, Q to quit."""
import csv
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from liveness import LEFT_EYE, MIN_DEPTH, NOSE, RIGHT_EYE, HOLD_FRAMES, TURN
from monitor import QUIET, PresenceMonitor
from phone import PhoneDetector

STARTUP_GRACE = 2.0  # seconds for webcam auto-exposure to settle
FROZEN_AFTER = 3.0   # seconds of identical frames before camera counts as frozen
FACE_GRACE = 1.0     # seconds a missed face or phone is remembered
PHONE_EVERY = 0.5    # phone check interval, so blinks are not missed
PHONE_CONFIRM = 2    # consecutive hits before a phone resets liveness
LOW_LIGHT_MEAN = 45  # show a subtle tip when the frame is very dim
LOG_FILE = Path("logs") / "events.csv"
SPEAK = "import sys, pyttsx3; e = pyttsx3.init(); e.say(sys.argv[1]); e.runAndWait()"
COLORS = {"PRESENT": (0, 210, 80), "CHECKING": (0, 180, 255)}


def open_camera(index=0):
    if sys.platform == "win32":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def draw_panel(frame, x1, y1, x2, y2, alpha=0.58):
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    overlay = frame[y1:y2, x1:x2]
    dark = np.zeros_like(overlay)
    cv2.addWeighted(dark, alpha, overlay, 1.0 - alpha, 0, overlay)


def draw_hud(frame, name, monitor, points, phone_box, low_light, now):
    color = COLORS.get(monitor.state, (0, 60, 255))
    h, w = frame.shape[:2]

    # Phone box so false or real detections are immediately visible.
    if phone_box is not None:
        px1, py1, px2, py2 = phone_box
        cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 60, 255), 2)
        cv2.putText(frame, "PHONE", (px1, max(20, py1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 60, 255), 2)

    # Face tracking box + nose/eye dots when landmarks are live on this frame.
    if points is not None:
        fx1, fy1 = points.min(axis=0).astype(int)
        fx2, fy2 = points.max(axis=0).astype(int)
        cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), color, 1)
        nose_pt = tuple(points[NOSE].astype(int))
        cv2.circle(frame, nose_pt, 3, color, -1)
        for eye in (LEFT_EYE, RIGHT_EYE):
            eye_pt = tuple(points[eye].mean(axis=0).astype(int))
            cv2.circle(frame, eye_pt, 2, color, -1)

    live = monitor.liveness
    in_check = monitor.state in ("CHECKING", "UNVERIFIED")
    panel_h = 152 if in_check else 68
    draw_panel(frame, 10, 10, min(w - 10, 470), panel_h)

    status = f"{name}: {monitor.state}"
    if monitor.state == "CHECKING":
        status += f" ({int(np.ceil(monitor.remaining(now)))}s)"
    cv2.putText(frame, status, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)

    face_tag = "face: LIVE" if points is not None else "face: NONE"
    if low_light:
        face_tag += " | low light"
    cv2.putText(frame, face_tag, (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)

    if in_check:
        cv2.putText(frame, live.prompt, (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
        if live.reference is None:
            metrics = f"eye {live.ear:.2f} | nose {live.nose:.2f} (aim 0.34-0.66)"
            cv2.putText(frame, metrics, (20, 118),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(frame, live.fail_reason, (20, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 220, 255), 1, cv2.LINE_AA)
        else:
            metrics = (f"turn {live.turn:+.2f}/{live.target:+.2f} | "
                       f"depth {live.depth:.3f}/{MIN_DEPTH:.3f} | "
                       f"hold {live.hold}/{HOLD_FRAMES}")
            cv2.putText(frame, metrics, (20, 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
            # Directional progress bar toward the target head turn.
            bar_x, bar_y, bar_w, bar_h = 20, 126, 220, 12
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (120, 120, 120), 1)
            fill = int(bar_w * live.progress)
            if fill > 0:
                if live.direction == "LEFT":
                    cv2.rectangle(frame, (bar_x + bar_w - fill, bar_y + 1),
                                  (bar_x + bar_w - 1, bar_y + bar_h - 1), color, -1)
                else:
                    cv2.rectangle(frame, (bar_x + 1, bar_y + 1),
                                  (bar_x + fill, bar_y + bar_h - 1), color, -1)
            cv2.putText(frame, live.fail_reason, (bar_x + bar_w + 10, bar_y + 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 220, 255), 1, cv2.LINE_AA)

    draw_panel(frame, 10, h - 34, 235, h - 8)
    cv2.putText(frame, "R: retry check   Q: quit", (20, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)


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
    camera = open_camera(0)
    if not camera.isOpened():
        print("Error: could not open webcam (index 0).")
        return

    mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.45,
        min_tracking_confidence=0.35,
    )
    detector = PhoneDetector()
    started = time.monotonic()
    monitor = PresenceMonitor(name, started)
    previous = None
    last_new_frame = started
    last_face = float("-inf")
    last_phone = float("-inf")
    last_scan = float("-inf")
    phone_hits = 0
    phone_box = None
    speaker = None

    def speak(text):
        nonlocal speaker
        # Skip if the previous alert is still speaking so voices never overlap.
        if speaker is not None and speaker.poll() is None:
            return
        speaker = subprocess.Popen([sys.executable, "-c", SPEAK, text])

    try:
        while True:
            ok, frame = camera.read()
            now = time.monotonic()
            points = None
            low_light = False

            if ok:
                frame = cv2.flip(frame, 1)   # mirror, so left means your left
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                mean_light = float(gray.mean())
                low_light = mean_light < LOW_LIGHT_MEAN
                dark = mean_light < 15
                # Webcams often repeat a frame, so only a long repeat counts.
                if previous is None or not np.array_equal(gray, previous):
                    last_new_frame = now
                frozen = now - last_new_frame >= FROZEN_AFTER
                previous = gray
                ok = not (dark or frozen)
            else:
                frame = np.zeros((480, 640, 3), np.uint8)
                time.sleep(0.05)

            if not ok and now - started < STARTUP_GRACE:
                ok = True  # let auto-exposure settle on startup

            if ok and previous is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = mesh.process(rgb)
                if result.multi_face_landmarks:
                    size = (frame.shape[1], frame.shape[0])
                    points = np.array([(m.x, m.y) for m in
                                       result.multi_face_landmarks[0].landmark[:468]]) * size
                    if now - last_scan >= PHONE_EVERY:
                        last_scan = now
                        box = detector.detect(rgb, points[NOSE])
                        if box is not None:
                            phone_hits += 1
                            phone_box = box
                            if phone_hits >= PHONE_CONFIRM:
                                last_phone = now
                        else:
                            phone_hits = 0
                            phone_box = None
                else:
                    phone_hits = 0
                    phone_box = None

            if points is not None:
                last_face = now
            face_found = now - last_face < FACE_GRACE
            on_phone = now - last_phone < FACE_GRACE
            if not on_phone:
                phone_box = None if phone_hits == 0 else phone_box

            finished, alert = monitor.update(now, ok, face_found, points, on_phone)
            if finished:
                log_event(name, *finished)
            if alert:
                print(alert)
                speak(alert)

            draw_hud(frame, name, monitor, points, phone_box, low_light, now)
            cv2.imshow("PresenceGuard (press R to retry, Q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                monitor.reset_challenge(now)
    finally:
        if monitor.state not in QUIET:
            log_event(name, monitor.state, time.monotonic() - monitor.since)
        camera.release()
        cv2.destroyAllWindows()
        mesh.close()
        detector.close()


if __name__ == "__main__":
    main()
