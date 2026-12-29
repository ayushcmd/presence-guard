import unittest

import numpy as np

from liveness import LEFT_EYE, RIGHT_EYE, Liveness, MIN_DEPTH, TURN, depth_score, nose_position
from monitor import PresenceMonitor


def head(yaw=0.0, flat=False, eyes=0.3, shift=0.0):
    """Project a synthetic 3D head (or a flat picture of one) to 2D pixels."""
    rng = np.random.default_rng(1)
    xy = rng.uniform(-0.8, 0.8, (468, 2))
    xy[234], xy[454], xy[1] = (-1, 0), (1, 0), (0, 0)
    for ids, cx in ((LEFT_EYE, -0.4), (RIGHT_EYE, 0.4)):
        w, h = 0.15, 0.3 * eyes
        xy[ids] = [(cx - w, -.3), (cx - .05, -.3 - h / 2), (cx + .05, -.3 - h / 2),
                   (cx + w, -.3), (cx + .05, -.3 + h / 2), (cx - .05, -.3 + h / 2)]
    z = np.zeros(468) if flat else -0.8 * np.clip(1 - xy[:, 0] ** 2, 0, 1)
    if not flat:
        z[[234, 454]] = 0
    a = np.radians(yaw)
    x = xy[:, 0] * np.cos(a) + z * np.sin(a)
    depth = 5 - xy[:, 0] * np.sin(a) + z * np.cos(a)
    return np.stack([x + shift, xy[:, 1]], 1) / depth[:, None] * 1000 + 300


def blink(target, start, **kw):
    for i, eyes in enumerate((0.3, 0.1, 0.3)):
        target(start + i * 0.1, head(eyes=eyes, **kw))


class LivenessTests(unittest.TestCase):
    def setUp(self):
        self.live = Liveness(choose=lambda _: "LEFT")

    def turn(self, flat, max_yaw=30):
        blink(self.live.update, 0, flat=flat)
        for i, yaw in enumerate((8, 16, 24, max_yaw, max_yaw, max_yaw)):
            self.live.update(1 + i * 0.1, head(yaw, flat=flat))
            self.live.update(1.05 + i * 0.1, head(max_yaw if i > 3 else yaw, flat=flat))

    def test_direction_of_nose(self):
        self.assertLess(nose_position(head(30)), 0.4)

    def test_flat_picture_has_no_depth(self):
        self.assertLess(depth_score(head(flat=True), head(35, flat=True)), 0.001)
        self.assertGreater(depth_score(head(), head(15)), MIN_DEPTH)

    def test_real_head_passes(self):
        self.turn(flat=False)
        self.assertTrue(self.live.verified)
        self.assertEqual(self.live.progress, 1.0)

    def test_flat_picture_fails(self):
        self.turn(flat=True, max_yaw=35)
        self.assertFalse(self.live.verified)
        self.assertLess(abs(self.live.turn), TURN)

    def test_shallow_blink_counts(self):
        for i, eyes in enumerate((0.31, 0.22, 0.31)):
            self.live.update(i * 0.1, head(eyes=eyes))
        self.assertIsNotNone(self.live.reference)

    def test_slightly_off_center_blink_counts(self):
        blink(self.live.update, 0, yaw=-12)  # nose_position ~ 0.62
        self.assertIsNotNone(self.live.reference)

    def test_heavily_turned_blink_prompts_center(self):
        blink(self.live.update, 0, yaw=-25)  # nose_position ~ 0.76
        self.assertIsNone(self.live.reference)
        self.assertIn("straight", self.live.prompt.lower())

    def test_brief_gap_does_not_reset_turn(self):
        blink(self.live.update, 0)
        self.assertIsNotNone(self.live.reference)
        # Simulate a 0.6s tracking drop followed by returning shifted.
        self.live.update(0.8, head(yaw=20, shift=0.5))
        self.assertIsNotNone(self.live.reference)

    def test_slow_blink_clears_and_allows_next_blink(self):
        self.live.update(0.0, head(eyes=0.3))
        self.live.update(0.1, head(eyes=0.1))
        self.live.update(1.5, head(eyes=0.3))  # too slow -> ignored & cleared
        self.assertIsNone(self.live.reference)
        blink(self.live.update, 2.0)
        self.assertIsNotNone(self.live.reference)

    def test_shaking_blink_rejected(self):
        self.live.update(0, head())
        self.live.update(0.1, head(eyes=0.1))
        self.live.update(0.2, head(shift=0.3))
        self.assertIsNone(self.live.reference)

    def test_reset_keeps_or_clears_history(self):
        self.live.update(0.0, head(eyes=0.31))
        self.live.reset(full=False)
        self.assertEqual(len(self.live.history), 1)
        self.live.reset(full=True)
        self.assertEqual(len(self.live.history), 0)

    def test_fail_reason_messages(self):
        self.assertIn("Blink", self.live.fail_reason)
        blink(self.live.update, 0)
        self.assertIn("LEFT", self.live.fail_reason)


class MonitorTests(unittest.TestCase):
    def test_away_alert_and_episode(self):
        m = PresenceMonitor("Ayush", 0)
        m.update(1, True, False)
        self.assertIn("not visible", m.update(11, True, False)[1])
        self.assertEqual(m.update(16, True, True, head())[0], ("AWAY", 15))

    def test_photo_becomes_unverified(self):
        m = PresenceMonitor("Ayush", 0)
        m.update(1, True, True, head(flat=True))
        self.assertIn("photo", m.update(16, True, True, head(flat=True))[1])

    def test_retry_resets_unverified_to_checking(self):
        m = PresenceMonitor("Ayush", 0)
        m.update(1, True, True, head(flat=True))
        m.update(16, True, True, head(flat=True))
        self.assertEqual(m.state, "UNVERIFIED")
        m.reset_challenge(17)
        self.assertEqual(m.state, "CHECKING")
        self.assertEqual(m.remaining(17), 15)

    def test_phone(self):
        m = PresenceMonitor("Ayush", 0)
        m.update(1, True, True, head(), True)
        self.assertIn("phone", m.update(4, True, True, head(), True)[1])


if __name__ == "__main__":
    unittest.main()
