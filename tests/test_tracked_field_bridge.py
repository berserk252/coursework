import math
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracked_velocity_field import TrackedVelocityField, TrackVelocityObservation
from tracked_field_bridge import ReconstructedDivCurl, observed_track_points
from flow_canvas import field_canvas, Text


def points(jacobian, time_s=0., scale=(1., 1.)):
    positions = [(30., 30.), (130., 30.), (30., 130.), (130., 130.)]
    scale = np.asarray(scale)
    return [TrackVelocityObservation(i, time_s, p,
        tuple(scale * (np.asarray(jacobian) @ (np.asarray(p) / scale) + [8., -3.])), 1., 0)
        for i, p in enumerate(positions)]


class TrackedFieldBridgeTests(unittest.TestCase):
    def make(self, fps=30., memory=0., scale=(1., 1.)):
        estimator = TrackedVelocityField(np.zeros((160, 160), np.int16), cell=20,
                                         source_scale_xy=scale)
        return ReconstructedDivCurl(estimator, cell=20, memory=memory, fps=fps)

    def test_source_derivatives_are_independent_of_fps_and_arrows_are_per_frame(self):
        jacobian = np.array([[.2, .3], [-.1, .4]])
        for fps in (15., 30., 60.):
            with self.subTest(fps=fps):
                field = self.make(fps=fps, scale=(.5, .25))
                field.update_observations(0., points(jacobian, scale=(.5, .25)))
                mask = field.derivative_support
                self.assertTrue(mask.any())
                np.testing.assert_allclose(field.div[mask], .6, atol=1e-12)
                np.testing.assert_allclose(field.rot[mask], -.4, atol=1e-12)
                np.testing.assert_allclose(field.grid[mask] * fps,
                    field.last_estimate.grid_velocity_px_s[mask], atol=1e-12)
                self.assertTrue(np.isnan(field.div[~mask]).all())

    def test_temporal_memory_uses_fresh_dt_and_does_not_restore_expired_support(self):
        field = self.make(fps=10., memory=.5)
        field.update_observations(0., points(np.eye(2) * .2))
        field.update_observations(.2, points(np.eye(2) * .6, .2))
        mask = field.active.copy()
        np.testing.assert_allclose(field.div[mask], 1., atol=1e-12)  # .25*.4+.75*1.2
        before = field.div.copy()
        field.update_observations(.3, None)
        np.testing.assert_array_equal(field.div, before)
        field.update_observations(.31, [])
        self.assertFalse(field.active.any())
        field.update_observations(.4, points(np.eye(2) * .6, .4))
        np.testing.assert_allclose(field.div[field.active], 1.2, atol=1e-12)
        field.update_observations(1., None)
        self.assertFalse(field.active.any())
        field.update_observations(1.1, points(np.eye(2), 1.1))
        np.testing.assert_allclose(field.div[field.active], 2., atol=1e-12)

    def test_csv_conversion_preserves_stationary_zero_without_modifying_rows(self):
        row = dict(track_id='1', time_s='1.25', velocity_valid='True', fresh_observation='True',
            confidence='.8', part='0', support_area_px='4', x1_source_px='40', x2_source_px='80',
            y1_source_px='60', y2_source_px='100', vx_px_s='0', vy_px_s='0')
        before = row.copy()
        result = observed_track_points([row], (.5, .25), 1.25)
        self.assertEqual(row, before)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].point_xy, (30., 20.))
        self.assertEqual(result[0].velocity_xy_px_s, (0., 0.))
        self.assertEqual(observed_track_points([{**row, 'velocity_valid': 'False'}], (.5, .25), 1.25), [])
        with self.assertRaises(ValueError):
            observed_track_points([row], (.5, .25), 1.)

    def test_fresh_after_unobserved_long_gap_does_not_mix_expired_history(self):
        field = self.make(memory=.9)
        field.update_observations(0., points(np.eye(2) * .2))
        field.update_observations(1., points(np.eye(2) * .6, 1.))
        np.testing.assert_allclose(field.div[field.active], 1.2, atol=1e-12)

    def test_constant_translation_has_no_roundoff_heat(self):
        field = self.make()
        field.update_observations(0., points(np.zeros((2, 2))))
        self.assertTrue(field.active.any())
        self.assertLess(np.nanmax(np.abs(field.div)), field.display_derivative_floor)
        self.assertGreaterEqual(field.scale_div, field.display_derivative_floor)
        # Remove arrows/text so only heat inside the plot can produce color.
        field.scale_arrow = 0.
        class NoText:
            def draw(self, *args, **kwargs):
                pass
        output = field_canvas(320, 240, np.zeros((160, 160, 3), np.uint8), field,
                              'div', NoText(), edges=False)
        plot = output[44:234, 6:196]
        np.testing.assert_array_equal(plot[..., 0], plot[..., 1])
        np.testing.assert_array_equal(plot[..., 1], plot[..., 2])

    def test_render_keeps_unknown_transparent_to_color_and_valid_zero_available(self):
        field = self.make()
        field.update_observations(0., points(np.array([[.2, .3], [-.1, .4]])))
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            output = field_canvas(320, 240, np.zeros((160, 160, 3), np.uint8), field, 'div', Text())
        self.assertEqual(output.shape, (240, 320, 3))
        self.assertEqual(output.dtype, np.uint8)
        field.update_observations(.25, points(np.zeros((2, 2)), .25))
        self.assertTrue(field.active.any())
        self.assertTrue(math.isfinite(field.stats['div_mean']))
        self.assertAlmostEqual(field.stats['div_mean'], 0., places=12)

    def test_render_clips_majority_grid_cell_to_exact_manual_part_pixels(self):
        labels = np.zeros((160, 160), np.int16)
        labels[73, 65] = -1  # Small unmarked hole inside a majority-road cell.
        field = ReconstructedDivCurl(TrackedVelocityField(labels, cell=20), cell=20, memory=0.)
        field.update_observations(0., points(np.eye(2) * .2))
        self.assertTrue(field.active[3, 3])
        field.scale_arrow = 0.
        class NoText:
            def draw(self, *args, **kwargs):
                pass
        output = field_canvas(242, 210, np.zeros((160, 160, 3), np.uint8), field,
                              'div', NoText(), edges=False)
        np.testing.assert_array_equal(output[44 + 73, 6 + 65], [240, 240, 240])


if __name__ == '__main__':
    unittest.main()
