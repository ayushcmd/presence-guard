import unittest

from monitor import PresenceMonitor, eye_aspect_ratio


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.m = PresenceMonitor("Ayush", 0)

    def test_alert_only_after_delay(self):
        self.assertIsNone(self.m.update(1, True, False)[1])
        self.assertIn("not visible", self.m.update(11, True, False)[1])
        self.assertIsNone(self.m.update(12, True, False)[1])

    def test_episode_recorded_on_return(self):
        self.m.update(1, True, False)
        self.assertEqual(self.m.update(16, True, True, 0.3)[0], ("AWAY", 15))

    def test_camera_off(self):
        self.m.update(1, False, False)
        self.assertIn("camera", self.m.update(11, False, False)[1])

    def test_no_blink_warns(self):
        self.m.update(1, True, True, 0.3)
        self.assertEqual(self.m.state, "CHECKING")
        self.assertIn("still photo", self.m.update(11, True, True, 0.3)[1])

    def test_blink_resets_timer(self):
        self.m.update(20, True, True, 0.1)
        self.m.update(21, True, True, 0.3)
        self.assertIsNone(self.m.update(35, True, True, 0.3)[1])

    def test_face_on_phone(self):
        self.assertIsNone(self.m.update(1, True, True, 0.3, True)[1])
        self.assertIn("phone", self.m.update(4, True, True, 0.3, True)[1])
        self.assertEqual(self.m.state, "PHONE")

    def test_eye_ratio(self):
        points = [(0, 0), (1, 1), (2, 1), (3, 0), (2, -1), (1, -1)]
        self.assertAlmostEqual(eye_aspect_ratio(points), 2 / 3)


if __name__ == "__main__":
    unittest.main()