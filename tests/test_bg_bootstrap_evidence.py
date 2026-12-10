"""Bootstrap trust needs independent motion-accepted appearance observations."""
import unittest

import cv2
import numpy as np

from bg_model import BackgroundModel


class BootstrapEvidenceTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.shape = (96, 160)
        self.road = np.ones(self.shape, bool)
        self.clear = np.zeros(self.shape, bool)
        self.roi = self.clear.copy()
        self.roi[30:66, 58:102] = True
        self.asphalt = np.full(self.shape, 180, np.uint8)
        self.bus = self.asphalt.copy()
        self.bus[self.roi] = 45
        self.probe = (48, 80)

    def bootstrap(self, quiet_last=True):
        model = BackgroundModel(5., self.road, delay_s=2.5)
        for i in range(model.bootstrap_n):
            moving = self.clear if quiet_last and i == model.bootstrap_n - 1 else self.roi
            model.update(self.bus, moving, self.clear)
        model.update(self.asphalt, self.clear, self.clear)
        return model

    def test_dominant_moving_car_and_one_quiet_sample_do_not_make_trusted_background(self):
        model = self.bootstrap()
        self.assertEqual(model.bootstrap_n, 12)
        self.assertEqual(model.cnt[self.probe], 1.)
        self.assertEqual(model.var[self.probe], 0.)
        self.assertFalse(model.trusted()[self.probe])
        foreground, known = model.foreground(self.asphalt)
        self.assertFalse(known[self.probe])
        self.assertFalse(foreground[self.probe])

    def test_no_quiet_samples_remain_unknown_and_finite_without_road_leak(self):
        model = self.bootstrap(quiet_last=False)
        self.assertEqual(model.cnt[self.probe], 0.)
        self.assertFalse(model.trusted()[self.probe])
        self.assertTrue(np.isfinite(model.bg).all())
        self.assertTrue(np.isfinite(model.var).all())
        # Even stationary samples outside the road are never counted.
        road = self.road.copy()
        road[:8] = False
        other = BackgroundModel(5., road, delay_s=2.5)
        for _ in range(other.delay_n + 1):
            other.update(self.asphalt, self.clear, self.clear)
        self.assertFalse(other.trusted()[:8].any())
        self.assertTrue((other.cnt[:8] == 0).all())

    def test_median_uses_only_quiet_appearance_not_the_dominant_moving_level(self):
        model = BackgroundModel(5., self.road, delay_s=2.5)
        for i in range(model.bootstrap_n):
            model.update(self.bus if i < 11 else self.asphalt,
                         self.roi if i < 11 else self.clear, self.clear)
        model.update(self.asphalt, self.clear, self.clear)
        self.assertEqual(model.cnt[self.probe], 1.)
        self.assertEqual(model.bg[self.probe], 180.)
        self.assertFalse(model.trusted()[self.probe])

    def test_revealed_painted_road_is_unknown_then_learns_through_existing_delay(self):
        model = self.bootstrap()
        painted = self.asphalt.copy()
        for x in range(64, 100, 8):
            painted[34:62, x:x+2] = 255
        initially_trusted = model.trusted()[self.probe]
        self.assertFalse(initially_trusted)
        # A frozen flow-gap cannot permanently freeze an unknown reference.
        # Learning is still delayed; it is not a current-frame replacement.
        for _ in range(model.delay_n):
            model.update(painted, self.clear, self.roi)
        self.assertFalse(model.trusted()[self.probe])
        for _ in range(100):
            model.update(painted, self.clear, self.roi)
            foreground, known = model.foreground(painted)
            self.assertFalse((foreground & ~known).any())
        foreground, known = model.foreground(painted)
        self.assertGreater(known[self.roi].mean(), .95)
        self.assertLess(foreground[self.roi].mean(), .01)
        self.assertAlmostEqual(float(model.bg[self.probe]), float(model.smooth(painted)[self.probe]), places=3)

    def test_new_stationary_object_is_not_absorbed_after_asphalt_is_trusted(self):
        model = BackgroundModel(5., self.road, delay_s=2.5)
        for _ in range(50):
            model.update(self.asphalt, self.clear, self.clear)
        self.assertTrue(model.trusted()[self.probe])
        for _ in range(160):
            model.update(self.bus, self.clear, self.roi)
        foreground, known = model.foreground(self.bus)
        self.assertTrue(known[self.probe])
        self.assertTrue(foreground[self.probe])
        self.assertEqual(model.bg[self.probe], 180.)


if __name__ == '__main__':
    unittest.main()
