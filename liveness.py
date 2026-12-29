"""Liveness challenge: a natural blink, then a random head turn with a depth check."""
import random

import cv2
import numpy as np

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
NOSE, LEFT_EDGE, RIGHT_EDGE = 1, 234, 454

EAR_CLOSED, EAR_OPEN = 0.21, 0.24
MAX_BLINK = 0.8         # seconds
MAX_BLINK_MOVE = 0.08   # head movement during a blink, in face widths
MAX_JUMP = 0.35         # movement between frames that means the face was swapped
TURN = 0.13             # change in nose position that counts as a head turn
MIN_DEPTH = 0.015       # a flat picture stays below this
HOLD_FRAMES = 3


def face_width(p):
    return float(np.linalg.norm(p[RIGHT_EDGE] - p[LEFT_EDGE])) or 1.0


def nose_position(p):
    """About 0.5 facing forward, lower to the left of the image, higher to the right."""
    axis = p[RIGHT_EDGE] - p[LEFT_EDGE]
    return float(np.dot(p[NOSE] - p[LEFT_EDGE], axis) / (np.dot(axis, axis) or 1.0))


def eye_aspect_ratio(p):
    width = np.linalg.norm(p[0] - p[3])
    height = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    return float(height / (2 * width)) if width else 0.0


def depth_score(before, after):
    """How badly a flat-surface transform explains the movement of the face.

    A photo is a plane, so one homography maps its points almost exactly.
    A real head has depth, so turning it leaves a larger error.
    """
    matrix, _ = cv2.findHomography(before.astype(np.float32), after.astype(np.float32), 0)
    if matrix is None:
        return 0.0
    mapped = cv2.perspectiveTransform(before.reshape(-1, 1, 2).astype(np.float32), matrix)
    error = np.sqrt(np.mean(np.sum((mapped.reshape(-1, 2) - after) ** 2, axis=1)))
    return float(error / face_width(after))


class Liveness:
    def __init__(self, choose=random.choice):
        self.choose = choose
        self.reset()

    def reset(self):
        self.verified = False
        self.reference = None     # frontal face saved at the first blink
        self.direction = None
        self.previous = None
        self.closed_at = None
        self.closed_nose = None
        self.last_blink = None
        self.hold = 0
        self.depth = 0.0

    @property
    def prompt(self):
        if self.verified:
            return ""
        if self.reference is None:
            return "Look straight and blink"
        return f"Turn your head {self.direction}"

    def update(self, now, points):
        """points is an (N, 2) array of face landmarks in pixels."""
        if self.previous is not None:
            width = face_width(self.previous)
            jump = np.linalg.norm(points[NOSE] - self.previous[NOSE]) / width
            scale = face_width(points) / width
            if jump > MAX_JUMP or not 0.75 < scale < 1.33:
                self.reset()
        self.previous = points
        blinked = self._blinked(now, points)
        if blinked:
            self.last_blink = now

        if self.verified:
            return
        if self.reference is None:
            if blinked and abs(nose_position(points) - 0.5) < 0.1:
                self.reference = points.copy()
                self.direction = self.choose(["LEFT", "RIGHT"])
            return
        change = nose_position(points) - nose_position(self.reference)
        turned = change < -TURN if self.direction == "LEFT" else change > TURN
        if turned:
            self.depth = depth_score(self.reference, points)
        self.hold = self.hold + 1 if turned and self.depth > MIN_DEPTH else 0
        if self.hold >= HOLD_FRAMES:
            self.verified = True
            self.last_blink = now

    def _blinked(self, now, p):
        ear = (eye_aspect_ratio(p[LEFT_EYE]) + eye_aspect_ratio(p[RIGHT_EYE])) / 2
        if ear < EAR_CLOSED and self.closed_at is None:
            self.closed_at, self.closed_nose = now, p[NOSE].copy()
        elif ear > EAR_OPEN and self.closed_at is not None:
            moved = np.linalg.norm(p[NOSE] - self.closed_nose) / face_width(p)
            natural = now - self.closed_at <= MAX_BLINK and moved <= MAX_BLINK_MOVE
            self.closed_at = None
            return natural
        return False
