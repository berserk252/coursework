"""CFR repeats preserve fresh-flow debounce without inventing movement."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow_filters import CleanFlow
from flow_holes import HoleDetector


class RepeatedFrameTests(unittest.TestCase):
    shape = (36, 60)
    fps = 30.0

    def detector(self, **kwargs):
        return HoleDetector(self.fps, np.zeros(self.shape, np.int16),
                            fill_px=0, soft_grow=False, **kwargs)

    def clean(self, moving):
        mask = np.full(self.shape, moving, bool) if np.isscalar(moving) else moving.copy()
        field = np.zeros(self.shape + (2,), np.float32)
        field[..., 0] = mask
        magnitude = mask.astype(np.float32)
        return CleanFlow(field, magnitude, magnitude, mask, np.ones(self.shape, np.float32))

    def test_alternating_fresh_motion_and_repeats_learn_actual_passes_and_mhi(self):
        hd = self.detector(pass_gap_s=0.1)
        for frame in range(90):
            active = any(start <= frame < start + 12 for start in (0, 30, 60))
            repeated = frame % 2 == 1
            previous = (hd.last_move.copy(), hd.b_last.copy(), hd.passes.copy(), hd.act.copy())
            hd.update(self.clean(active and not repeated), frame / self.fps,
                      repeated_frame=repeated)
            if repeated:
                np.testing.assert_array_equal(hd.last_move, previous[0])
                np.testing.assert_array_equal(hd.b_last, previous[1])
                np.testing.assert_array_equal(hd.passes, previous[2])
                np.testing.assert_allclose(hd.act, previous[3] * hd.a_act, atol=1e-7)
                self.assertEqual(hd.gate_stats['moving_cells'], 0)
        np.testing.assert_array_equal(hd.passes, 3)
        np.testing.assert_allclose(hd.last_move, 70 / self.fps)
        np.testing.assert_allclose(hd.b_last, 70 / self.fps)
        self.assertEqual(hd.gate_stats['passes3_cells'], hd.gh * hd.gw)
        self.assertEqual(hd.gate_stats['max_passes'], 3)

    def test_short_repeats_do_not_split_one_continuous_pass(self):
        hd = self.detector(pass_gap_s=0.01)
        for frame in range(20):
            hd.update(self.clean(frame % 2 == 0), frame / self.fps,
                      repeated_frame=frame % 2 == 1)
        np.testing.assert_array_equal(hd.passes, 1)

    def test_repeats_are_never_current_motion_even_with_zero_fraction_threshold(self):
        hd = self.detector(move_frac=0.0)
        hd.update(self.clean(True), 0.0)
        hd.update(self.clean(True), 1 / self.fps)
        last_move, b_last = hd.last_move.copy(), hd.b_last.copy()
        hd.update(self.clean(True), 2 / self.fps, repeated_frame=True)
        self.assertEqual(hd.gate_stats['moving_cells'], 0)
        np.testing.assert_array_equal(hd.last_move, last_move)
        np.testing.assert_array_equal(hd.b_last, b_last)

    def test_single_motion_spike_followed_by_repeats_is_not_confirmed(self):
        hd = self.detector()
        hd.update(self.clean(True), 0.0)
        # Even a caller retaining an old flow mask cannot turn holds into evidence.
        for frame in range(1, 91):
            hd.update(self.clean(True), frame / self.fps, repeated_frame=True)
        self.assertFalse(hd.passes.any())
        self.assertFalse(np.isfinite(hd.last_move).any())
        self.assertFalse(np.isfinite(hd.b_last).any())
        self.assertFalse(hd.prev_raw.any())
        self.assertFalse(hd.b_prev.any())
        self.assertFalse(hd.prev_move.any())
        self.assertFalse(hd.occl.any())
        self.assertAlmostEqual(hd.w_now, 1 - hd.a_now ** 91)
        np.testing.assert_allclose(hd.act, hd.a_act ** 91, rtol=1e-5)

    def test_fresh_confirmation_expires_after_long_hold_or_timestamp_gap(self):
        for repeated_updates in (False, True):
            with self.subTest(repeated_updates=repeated_updates):
                hd = self.detector()
                hd.update(self.clean(True), 0.0)
                if repeated_updates:
                    for frame in range(1, 31):
                        hd.update(self.clean(False), frame / self.fps, repeated_frame=True)
                hd.update(self.clean(True), 1.0)
                self.assertFalse(hd.passes.any())
                self.assertFalse(np.isfinite(hd.b_last).any())
                hd.update(self.clean(True), 1.0 + 1 / self.fps)
                np.testing.assert_array_equal(hd.passes, 1)

    def test_fresh_negative_mask_breaks_confirmation_across_repeats(self):
        hd = self.detector()
        for frame, active in ((0, True), (2, False), (4, True)):
            hd.update(self.clean(active), frame / self.fps)
            hd.update(self.clean(False), (frame + 1) / self.fps, repeated_frame=True)
        self.assertFalse(hd.passes.any())
        self.assertFalse(np.isfinite(hd.b_last).any())

    def confirmed_hole(self):
        hd = self.detector(min_passes=1, pass_gap_s=0.1, idle_min_s=0.3, gap_k=0.1,
                           arr_min=0.0, ring_ratio=0.0, confirm_s=0.1,
                           occl_max_s=0.3, min_cells=1)
        quiet = np.ones(self.shape, bool)
        cell = hd.cell
        quiet[2 * cell:4 * cell, 4 * cell:6 * cell] = False
        state = None
        for frame in range(31):
            repeated = frame % 2 == 1
            motion = np.ones(self.shape, bool) if frame < 6 else quiet
            state = hd.update(self.clean(False if repeated else motion), frame / self.fps,
                              repeated_frame=repeated)
        self.assertTrue(state.holes)
        return hd, state.holes[0].cells.copy()

    def test_long_hold_advances_idle_and_hole_age_without_moving_timestamps(self):
        hd, cells = self.confirmed_hole()
        last_move = hd.last_move.copy()
        b_last = hd.b_last.copy()
        initial_idle = hd.state.holes[0].idle_s
        initial_age = hd.state.holes[0].age_s
        for frame in range(31, 61):
            state = hd.update(self.clean(False), frame / self.fps, repeated_frame=True)
        self.assertTrue(state.holes)
        self.assertAlmostEqual(state.holes[0].idle_s, initial_idle + 1.0)
        self.assertAlmostEqual(state.holes[0].age_s, initial_age + 1.0)
        np.testing.assert_array_equal(hd.last_move, last_move)
        np.testing.assert_array_equal(hd.b_last, b_last)
        self.assertTrue(np.isfinite(hd.hole_since[cells]).all())

    def test_stop_can_become_a_hole_during_repeated_frames(self):
        hd = self.detector(min_passes=1, pass_gap_s=0.1, idle_min_s=0.3, gap_k=0.1,
                           arr_min=0.0, ring_ratio=0.0, confirm_s=0.1, min_cells=1)
        # Other lanes have a real recent motion history to form the ring.
        for frame in range(3):
            hd.update(self.clean(True), frame / self.fps)
        stopped = np.ones(self.shape, bool)
        cell = hd.cell
        stopped[2 * cell:4 * cell, 4 * cell:6 * cell] = False
        hd.update(self.clean(stopped), 3 / self.fps)
        for frame in range(4, 31):
            state = hd.update(self.clean(False), frame / self.fps, repeated_frame=True)
        self.assertTrue(state.holes)
        self.assertGreaterEqual(state.holes[0].idle_s, hd.idle_min_s)

    def test_continuous_fresh_motion_with_repeats_releases_confirmed_hole(self):
        hd, cells = self.confirmed_hole()
        released_at = None
        for frame in range(31, 55):
            repeated = frame % 2 == 1
            hd.update(self.clean(not repeated), frame / self.fps, repeated_frame=repeated)
            if not np.isfinite(hd.hole_since[cells]).any():
                released_at = frame / self.fps
                break
        self.assertIsNotNone(released_at)
        self.assertGreater(released_at - 34 / self.fps, hd.occl_max_s)
        self.assertLess(released_at, 1.7)

    def test_a_frozen_moving_image_does_not_keep_occlusion_alive(self):
        hd, cells = self.confirmed_hole()
        for frame in (32, 34):
            hd.update(self.clean(True), frame / self.fps)
        last_move = hd.last_move.copy()
        for frame in range(35, 66):
            hd.update(self.clean(False), frame / self.fps, repeated_frame=True)
        self.assertFalse(hd.occl.any())
        np.testing.assert_array_equal(hd.last_move, last_move)
        self.assertTrue(np.isfinite(hd.hole_since[cells]).all())

    def test_invalid_cut_and_explicit_reset_clear_fresh_confirmation(self):
        for discontinuity in ('invalid', 'cut', 'reset'):
            with self.subTest(discontinuity=discontinuity):
                hd = self.detector()
                hd.update(self.clean(True), 0.0)
                if discontinuity == 'invalid':
                    state = hd.state
                    self.assertIs(hd.update(self.clean(True), 1 / self.fps, valid=False), state)
                elif discontinuity == 'cut':
                    hd.update(self.clean(False), 1 / self.fps, cut=True, repeated_frame=True)
                else:
                    hd.reset()
                    self.assertEqual(hd.gate_stats, {})
                hd.update(self.clean(True), 2 / self.fps)
                self.assertFalse(hd.passes.any())
                self.assertFalse(np.isfinite(hd.b_last).any())
                hd.update(self.clean(True), 3 / self.fps)
                np.testing.assert_array_equal(hd.passes, 1)

    def test_default_fresh_frames_keep_two_frame_noise_gate_and_passes(self):
        hd = self.detector(pass_gap_s=0.1)
        expected_passes = 0
        for frame in range(40):
            active = frame in (0, 4, 5, 6, 7, 24, 25, 26, 27)
            if frame in (5, 25):
                expected_passes += 1
            hd.update(self.clean(active), frame / self.fps)
            np.testing.assert_array_equal(hd.passes, expected_passes)
            if frame == 0:
                self.assertFalse(np.isfinite(hd.b_last).any())
            if frame in (5, 6, 7, 25, 26, 27):
                np.testing.assert_allclose(hd.last_move, frame / self.fps)
                np.testing.assert_allclose(hd.b_last, frame / self.fps)


if __name__ == '__main__':
    unittest.main()
