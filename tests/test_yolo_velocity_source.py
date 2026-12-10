import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vehicle_tracker import MotionState, Vehicle
from yolo_velocity_source import YoloVelocitySource, VELOCITY_TRACK_FIELDS


def car(ident, t, x=20, y=20, confidence=0.9, mask=None):
    return Vehicle(ident, np.array([x, y, x + 12, y + 12], np.float32), "car", confidence,
                   mask, MotionState(), t, "synthetic")


class FakeTracker:
    def __init__(self, schedule):
        self.schedule = schedule
        self.current = []
        self.calls = []
        self.resets = 0
        self.metadata_calls = 0

    def update(self, frame, t, labels=None, inference_frame=None):
        self.calls.append((t, inference_frame, frame.shape[:2], labels))
        if t in self.schedule:
            self.current = self.schedule[t]
            return self.current, True
        return self.current, False

    def reset(self):
        self.current = []
        self.resets += 1

    def metadata(self):
        self.metadata_calls += 1
        return {"tracker": "synthetic", "models": []}


class YoloVelocityTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((80, 120, 3), np.uint8)
        self.road = np.ones((80, 120), bool)

    def test_velocity_uses_seconds_and_original_resize_independent_of_fps_hz(self):
        for fps in (10, 30):
            for hz in (2, 5):
                times = [float(t) for t in np.linspace(0, 1, hz + 1)]
                tracker = FakeTracker({t: [car(1, t, x=20 + 10 * t, y=20 + 5 * t)] for t in times})
                source = YoloVelocitySource(fps, scale=(0.5, 0.25), hz=hz, tracker=tracker)
                for t in times:
                    result = source.update(self.frame, t)
                self.assertTrue(result.support.any())
                velocity = np.median(result.flow[result.support], axis=0)
                np.testing.assert_allclose(velocity * fps, [10, 5], atol=2e-5)
                self.assertAlmostEqual(result.object_speeds_px_s[0], math.hypot(20, 20), places=4)
                self.assertAlmostEqual(result.track_rows[0]["vx_px_s"], 20, places=4)
                self.assertAlmostEqual(result.track_rows[0]["vy_px_s"], 20, places=4)

    def test_t_zero_and_true_stopped_zero_are_distinct_from_unknown(self):
        tracker = FakeTracker({0.0: [car(1, 0)], 0.25: [car(1, 0.25)], 0.5: []})
        source = YoloVelocitySource(30, tracker=tracker)
        warm = source.update(self.frame, 0)
        self.assertTrue(warm.occupancy.any())
        self.assertFalse(warm.support.any())
        self.assertTrue(math.isnan(warm.mean_speed_px_s))
        self.assertFalse(warm.track_rows[0]["velocity_valid"])
        stopped = source.update(self.frame, 0.25)
        self.assertTrue(stopped.support.any())
        self.assertFalse(stopped.clean.moving.any())
        self.assertEqual(stopped.object_speeds_px_s, [0.0])
        self.assertEqual(stopped.mean_speed_px_s, 0)
        self.assertTrue(stopped.track_rows[0]["velocity_valid"])
        self.assertTrue(np.isnan(stopped.velocity_px_s[~stopped.support]).all())
        self.assertTrue(np.equal(stopped.velocity_px_s[stopped.support], 0).all())
        self.assertTrue(stopped.clean.road_w.all())
        self.assertTrue(stopped.clean.observation_support.any())
        missing = source.update(self.frame, 0.5)
        self.assertFalse(missing.support.any())
        self.assertTrue(math.isnan(missing.median_speed_px_s))
        self.assertEqual(missing.object_speeds_px_s, [])

    def test_causal_hold_translates_geometry_then_expires(self):
        tracker = FakeTracker({0.0: [car(1, 0)], 0.25: [car(1, 0.25, x=25)]})
        source = YoloVelocitySource(30, tracker=tracker)
        source.update(self.frame, 0)
        fresh = source.update(self.frame, 0.25)
        held = source.update(self.frame, 0.35)
        self.assertFalse(held.observed)
        self.assertFalse(held.observation_support.any())
        self.assertTrue(held.support.any())
        self.assertEqual(held.track_rows, [])
        self.assertAlmostEqual(float(held.vehicles[0].box[0] - fresh.vehicles[0].box[0]), 2, places=4)
        # Geometry in the tracker's cached detection is never mutated.
        self.assertEqual(float(tracker.current[0].box[0]), 25)
        expired = source.update(self.frame, 0.7)
        self.assertFalse(expired.support.any())
        self.assertFalse(expired.vehicles)

    def test_segmentation_is_clipped_to_road_and_other_road_is_unknown(self):
        mask = np.zeros((80, 120), bool)
        mask[23:28, 23:28] = True
        road = self.road.copy()
        road[:, :25] = False
        tracker = FakeTracker({0.0: [car(1, 0, mask=mask)], 0.25: [car(1, 0.25, mask=mask)]})
        source = YoloVelocitySource(30, tracker=tracker)
        source.update(self.frame, 0, road)
        result = source.update(self.frame, 0.25, road)
        np.testing.assert_array_equal(result.support, mask & road)
        self.assertEqual(result.track_rows[0]["support_kind"], "segmentation")
        self.assertEqual(result.track_rows[0]["support_area_px"], 15)
        self.assertFalse(result.support[30, 30])

    def test_opposing_overlapping_tracks_do_not_average_into_false_zero(self):
        mask = np.zeros((80, 120), bool)
        mask[20:32, 20:32] = True
        tracker = FakeTracker({0.0: [car(1, 0, confidence=0.8, mask=mask), car(2, 0, confidence=0.95, mask=mask)],
                               0.25: [car(1, 0.25, x=25, confidence=0.8, mask=mask), car(2, 0.25, x=15, confidence=0.95, mask=mask)]})
        source = YoloVelocitySource(30, tracker=tracker)
        source.update(self.frame, 0)
        result = source.update(self.frame, 0.25)
        np.testing.assert_allclose(result.velocity_px_s[result.support, 0], -20)
        self.assertTrue(result.clean.moving[result.support].all())
        self.assertEqual(result.object_speeds_px_s, [20, 20])

    def test_gap_invalid_image_and_cut_do_not_inherit_old_velocity_or_stop(self):
        tracker = FakeTracker({0.0: [car(1, 0)], 0.25: [car(1, 0.25, x=25)],
                               2.0: [car(1, 2, x=25)], 2.25: [car(1, 2.25, x=25)],
                               3.0: [car(1, 3, x=25)], 0.5: [car(1, 0.5)]})
        source = YoloVelocitySource(30, tracker=tracker)
        source.update(self.frame, 0)
        self.assertTrue(source.update(self.frame, 0.25).support.any())
        self.assertFalse(source.update(self.frame, 2).support.any())
        self.assertEqual(source.update(self.frame, 2.25).object_speeds_px_s, [0])
        self.assertFalse(source.update(self.frame, 2.5, valid=False).support.any())
        self.assertFalse(source.update(self.frame, 3).support.any())
        self.assertFalse(source.update(self.frame, 0.5, cut=True).support.any())
        self.assertEqual(tracker.resets, 1)
        with self.assertRaises(ValueError):
            source.update(self.frame, 0.4)

    def test_manual_parts_include_stopped_vehicles_in_speed_statistics(self):
        labels = np.zeros((80, 120), np.int32)
        labels[:, 60:] = 1
        tracker = FakeTracker({0.0: [car(1, 0), car(2, 0, x=70)],
                               0.25: [car(1, 0.25), car(2, 0.25, x=75)]})
        source = YoloVelocitySource(30, scale=0.5, tracker=tracker)
        source.update(self.frame, 0, labels=labels)
        result = source.update(self.frame, 0.25, labels=labels, frame_index=123)
        self.assertEqual(result.part_speeds_px_s, {0: 0, 1: 40})
        self.assertEqual(result.mean_speed_px_s, 20)
        self.assertEqual([v.part for v in result.vehicles], [0, 1])
        self.assertEqual(set(result.track_rows[0]), set(VELOCITY_TRACK_FIELDS))
        self.assertEqual(result.track_rows[0]["frame"], 123)

    def test_source_frames_pass_through_and_metadata_is_cached_without_gt_api(self):
        original = np.zeros((160, 240, 3), np.uint8)
        tracker = FakeTracker({0.0: []})
        source = YoloVelocitySource(30, scale=0.5, tracker=tracker)
        source.update(self.frame, 0, inference_frame=original)
        self.assertIs(tracker.calls[0][1], original)
        source.metadata()
        metadata = source.metadata()
        self.assertEqual(tracker.metadata_calls, 1)
        self.assertEqual(metadata["device"], "cpu")
        self.assertFalse(metadata["manual_event_time_used_for_detection"])
        self.assertFalse(metadata["manual_event_bbox_used_for_detection"])
        with self.assertRaises(TypeError):
            source.update(self.frame, 0.1, event_time=0.1)

    def test_full_resize_then_odd_crop_preserves_source_velocities(self):
        original = np.zeros((98, 130, 3), np.uint8)
        processing = np.zeros((48, 64, 3), np.uint8)
        mask = np.ones((49, 65), bool)
        tracker = FakeTracker({0.0: [car(1, 0, x=50, y=37, mask=mask)],
                               0.25: [car(1, 0.25, x=52, y=37, mask=mask)]})
        source = YoloVelocitySource(30, scale=(65/130, 49/98), tracker=tracker)
        labels = np.zeros((48, 64), np.int32)
        source.update(processing, 0, inference_frame=original, labels=labels)
        result = source.update(processing, 0.25, inference_frame=original, labels=labels)
        self.assertEqual(tracker.calls[-1][2], (49, 65))
        self.assertIs(tracker.calls[-1][1], original)
        self.assertTrue((tracker.calls[-1][3][-1] == -1).all())
        self.assertTrue((tracker.calls[-1][3][:, -1] == -1).all())
        self.assertEqual(result.support.shape, (48, 64))
        self.assertEqual(result.vehicles[0].mask.shape, (48, 64))
        self.assertEqual(float(result.vehicles[0].box[2]), 64)
        self.assertEqual(float(result.vehicles[0].box[3]), 48)
        self.assertAlmostEqual(result.track_rows[0]["vx_px_s"], 16)


if __name__ == "__main__":
    unittest.main()
