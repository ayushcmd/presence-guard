"""Presence logic, kept free of camera code so it can be tested."""

ALERT_DELAY = 10      # seconds a problem must last before the first alert
PHONE_DELAY = 3       # seconds a face must stay on a phone before the alert
REPEAT_EVERY = 30     # seconds between repeated alerts
FIRST_BLINK_LIMIT = 10  # seconds a new face has to blink
NO_BLINK_LIMIT = 15     # seconds without a blink after that
EAR_CLOSED = 0.21     # eye aspect ratio below this counts as closed

MESSAGES = {
    "CAMERA_OFF": "{name}, the camera appears to be off or frozen",
    "AWAY": "{name} is not visible on the screen",
    "PHONE": "{name}, a face is being shown on a phone screen",
    "STILL": "{name} is possibly inactive. It may be a still photo",
}


def eye_aspect_ratio(p):
    """p is six (x, y) eye points: corner, top, top, corner, bottom, bottom."""
    def dist(a, b):
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
    width = dist(p[0], p[3])
    return (dist(p[1], p[5]) + dist(p[2], p[4])) / (2 * width) if width else 0.0


class PresenceMonitor:
    def __init__(self, name, now):
        self.name = name
        self.state = "PRESENT"
        self.since = now
        self.last_alert = None
        self.last_blink = now
        self.eyes_closed = False
        self.face_since = None
        self.verified = False

    def update(self, now, camera_ok, face_found, ear=None, on_phone=False):
        """Return (finished_episode or None, alert text or None)."""
        if not camera_ok or not face_found or on_phone:
            state = ("CAMERA_OFF" if not camera_ok
                     else "AWAY" if not face_found else "PHONE")
            # The next face has to prove again that it is live.
            self.face_since = None
            self.verified = False
            self.eyes_closed = False
        else:
            if self.face_since is None:
                self.face_since = now
            if ear is not None:
                if ear < EAR_CLOSED:
                    self.eyes_closed = True
                elif self.eyes_closed:
                    self.eyes_closed = False
                    self.verified = True
                    self.last_blink = now
            if self.verified:
                state = "STILL" if now - self.last_blink >= NO_BLINK_LIMIT else "PRESENT"
            else:
                state = "STILL" if now - self.face_since >= FIRST_BLINK_LIMIT else "CHECKING"

        finished = None
        if state != self.state:
            if self.state not in ("PRESENT", "CHECKING"):
                finished = (self.state, now - self.since)
            self.state, self.since, self.last_alert = state, now, None

        alert = None
        delay = {"STILL": 0, "PHONE": PHONE_DELAY}.get(state, ALERT_DELAY)
        if state in MESSAGES and now - self.since >= delay:
            if self.last_alert is None or now - self.last_alert >= REPEAT_EVERY:
                self.last_alert = now
                alert = MESSAGES[state].format(name=self.name)
        return finished, alert