"""Presence states and alert timers."""
from liveness import Liveness

ALERT_DELAY = 10       # camera off or away
PHONE_DELAY = 3        # face on a phone
CHALLENGE_LIMIT = 15   # time to pass the liveness challenge
REVERIFY_AFTER = 30    # no blink for this long: verify again
REPEAT_EVERY = 30
QUIET = ("PRESENT", "CHECKING")

MESSAGES = {
    "CAMERA_OFF": "{name}, the camera appears to be off or frozen",
    "AWAY": "{name} is not visible on the screen",
    "PHONE": "{name}, a face is being shown on a phone screen",
    "UNVERIFIED": "{name} could not be verified. It may be a photo",
}


class PresenceMonitor:
    def __init__(self, name, now, liveness=None):
        self.name = name
        self.liveness = liveness or Liveness()
        self.state = "CHECKING"
        self.since = now
        self.last_alert = None
        self.check_started = None

    def reset_challenge(self, now):
        """Start a fresh liveness challenge while keeping the eye baseline."""
        self.liveness.reset(full=False)
        self.check_started = now
        self.state = "CHECKING"
        self.since = now
        self.last_alert = None

    def remaining(self, now):
        """Seconds left before CHECKING becomes UNVERIFIED."""
        if self.check_started is None:
            return CHALLENGE_LIMIT
        return max(0.0, CHALLENGE_LIMIT - (now - self.check_started))

    def update(self, now, camera_ok, face_found, points=None, on_phone=False):
        """Return (finished episode or None, alert text or None)."""
        live = self.liveness
        if not camera_ok or not face_found or on_phone:
            state = ("CAMERA_OFF" if not camera_ok
                     else "AWAY" if not face_found else "PHONE")
            live.reset(full=False)
            self.check_started = None
        else:
            if points is not None:
                live.update(now, points)
            if live.verified and now - live.last_blink >= REVERIFY_AFTER:
                live.reset(full=False)
            if live.verified:
                state, self.check_started = "PRESENT", None
            else:
                if self.check_started is None:
                    self.check_started = now
                late = now - self.check_started >= CHALLENGE_LIMIT
                state = "UNVERIFIED" if late else "CHECKING"

        finished = None
        if state != self.state:
            if self.state not in QUIET:
                finished = (self.state, now - self.since)
            self.state, self.since, self.last_alert = state, now, None

        alert = None
        delay = {"PHONE": PHONE_DELAY, "UNVERIFIED": 0}.get(state, ALERT_DELAY)
        if state in MESSAGES and now - self.since >= delay:
            if self.last_alert is None or now - self.last_alert >= REPEAT_EVERY:
                self.last_alert = now
                alert = MESSAGES[state].format(name=self.name)
        return finished, alert
