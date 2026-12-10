"""Analytic and causal checks, independent of accident annotations/metrics."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracked_velocity_field import (TrackVelocityObservation, TrackedVelocityField,
                                    jacobian_to_source)


POINTS = np.array([[24., 24.], [104., 24.], [104., 104.], [24., 104.],
                   [64., 32.], [96., 64.], [64., 96.], [32., 64.]])


def observations(points=POINTS, matrix=None, offset=(0., 0.), t=0., confidence=None, ids=None):
    matrix = np.zeros((2, 2)) if matrix is None else np.asarray(matrix, float)
    offset = np.asarray(offset, float)
    confidence = np.ones(len(points)) if confidence is None else confidence
    ids = range(len(points)) if ids is None else ids
    return [TrackVelocityObservation(ident, t, tuple(point), tuple(matrix @ point + offset), float(weight))
            for ident, point, weight in zip(ids, points, confidence)]


class AnalyticFieldTests(unittest.TestCase):
    def model(self, **options):
        return TrackedVelocityField(np.zeros((128, 128), np.int16), cell=16,
                                    radius_px=120., **options)

    def assert_affine(self, matrix, offset=(0., 0.), points=POINTS, confidence=None):
        model = self.model()
        result = model.update(0., observations(points, matrix, offset, confidence=confidence))
        self.assertTrue(result.estimated_mask.any())
        query = model.grid_points_xy[result.estimated_mask]
        expected = query @ np.asarray(matrix).T + offset
        np.testing.assert_allclose(result.grid_velocity_px_s[result.estimated_mask], expected, atol=1e-10)
        expected_jacobian = np.broadcast_to(matrix, result.jacobian_processing_per_s[result.estimated_mask].shape)
        np.testing.assert_allclose(result.jacobian_processing_per_s[result.estimated_mask], expected_jacobian, atol=1e-11)
        np.testing.assert_allclose(result.divergence_per_s[result.estimated_mask], np.trace(matrix), atol=1e-11)
        np.testing.assert_allclose(result.curl_source_per_s[result.estimated_mask], matrix[1, 0] - matrix[0, 1], atol=1e-11)
        self.assertTrue(np.isnan(result.grid_velocity_px_s[~result.estimated_mask]).all())
        self.assertTrue(np.isnan(result.jacobian_processing_per_s[~result.estimated_mask]).all())
        self.assertTrue((result.confidence[result.estimated_mask] > 0).all())
        self.assertTrue((result.confidence <= 1).all())
        self.assertLess(float(np.nanmax(result.residual_rms_px_s)), 1e-10)
        return model, result

    def test_translation_has_zero_divergence_and_curl(self):
        self.assert_affine(np.zeros((2, 2)), offset=(12., -7.))

    def test_supported_stationary_zero_is_valid_distinct_from_unknown(self):
        model, result = self.assert_affine(np.zeros((2, 2)))
        self.assertTrue(np.isfinite(result.divergence_per_s[result.estimated_mask]).all())
        unknown = self.model().update(0.)
        self.assertFalse(unknown.estimated_mask.any())
        self.assertTrue(np.isnan(unknown.grid_velocity_px_s).all())
        self.assertTrue(np.isnan(unknown.divergence_per_s).all())

    def test_expansion_divergence_is_twice_expansion_rate(self):
        self.assert_affine(np.eye(2) * .07, offset=(-3., 8.))

    def test_rotation_curl_is_twice_angular_rate(self):
        omega = .09
        self.assert_affine(np.array([[0., -omega], [omega, 0.]]), offset=(3., -2.))

    def test_affine_shear_and_unequal_weights_are_exact(self):
        matrix = np.array([[.08, -.02], [.03, -.04]])
        points = np.vstack([POINTS, [[40., 37.], [42., 35.], [38., 39.]]])
        weights = np.array([.4, .9, .7, .55, .8, .6, .35, .95, .6, .7, .8])
        self.assert_affine(matrix, (4., -1.), points, weights)
        self.assert_affine(np.array([[0., .13], [0., 0.]]), (2., 3.))

    def test_uniform_weight_scaling_does_not_change_fit_or_geometry(self):
        matrix = np.array([[.02, .01], [-.04, .03]])
        confidence = np.array([.3, .4, .45, .35, .5, .3, .45, .4])
        first = self.model().update(0., observations(matrix=matrix, confidence=confidence))
        second = self.model().update(0., observations(matrix=matrix, confidence=confidence * 2))
        np.testing.assert_array_equal(first.estimated_mask, second.estimated_mask)
        np.testing.assert_allclose(first.grid_velocity_px_s, second.grid_velocity_px_s, atol=1e-11, equal_nan=True)
        np.testing.assert_allclose(first.effective_sample_size, second.effective_sample_size, atol=1e-11, equal_nan=True)
        np.testing.assert_allclose(first.condition_number, second.condition_number, atol=1e-11, equal_nan=True)

    def test_anisotropic_resize_restores_source_jacobian_and_curl(self):
        source_matrix = np.array([[.04, -.07], [.11, -.02]])
        scale = np.array([.5, .8])
        processing_matrix = np.diag(scale) @ source_matrix @ np.diag(1 / scale)
        model = self.model(source_scale_xy=tuple(scale))
        result = model.update(0., observations(matrix=processing_matrix, offset=(1., 4.)))
        self.assertTrue(result.estimated_mask.any())
        np.testing.assert_allclose(result.jacobian_source_per_s[result.estimated_mask],
            np.broadcast_to(source_matrix, result.jacobian_source_per_s[result.estimated_mask].shape), atol=1e-11)
        np.testing.assert_allclose(result.divergence_per_s[result.estimated_mask], np.trace(source_matrix), atol=1e-11)
        np.testing.assert_allclose(result.curl_source_per_s[result.estimated_mask], .18, atol=1e-11)
        self.assertFalse(np.allclose(result.curl_processing_per_s[result.estimated_mask], .18))
        np.testing.assert_allclose(jacobian_to_source(processing_matrix, scale), source_matrix, atol=1e-12)


class GeometryTests(unittest.TestCase):
    def test_fewer_than_four_or_collinear_tracks_are_unavailable(self):
        labels = np.zeros((128, 128), np.int16)
        small = TrackedVelocityField(labels, cell=16, radius_px=160.).update(0., observations(POINTS[:3]))
        self.assertFalse(small.estimated_mask.any())
        line = np.column_stack([np.linspace(20., 108., 8), np.full(8, 64.)])
        collinear = TrackedVelocityField(labels, cell=16, radius_px=160.).update(0., observations(line))
        self.assertFalse(collinear.estimated_mask.any())
        self.assertGreater(collinear.diagnostics['reason_counts'].get('rank_deficient_geometry', 0), 0)
        line[:, 1] += np.array([1., -1.] * 4) * 1e-5
        nearly = TrackedVelocityField(labels, cell=16, radius_px=160.).update(0., observations(line))
        self.assertFalse(nearly.estimated_mask.any())
        self.assertGreater(nearly.diagnostics['reason_counts'].get('ill_conditioned_geometry', 0), 0)

    def test_one_high_confidence_track_cannot_supply_four_effective_samples(self):
        # Isolate the effective-size guard from the independent condition gate.
        model = TrackedVelocityField(np.zeros((128, 128), np.int16), cell=16,
                                     radius_px=180., max_condition=1e8)
        result = model.update(0., observations(confidence=[1.] + [.00001] * 7))
        self.assertFalse(result.estimated_mask.any())
        self.assertGreater(result.diagnostics['reason_counts'].get('low_effective_sample_size', 0), 0)

    def test_radius_and_convex_hull_forbid_long_range_extrapolation(self):
        labels = np.zeros((128, 128), np.int16)
        corners = np.array([[24., 24.], [104., 24.], [104., 104.], [24., 104.]])
        limited = TrackedVelocityField(labels, cell=16, radius_px=30.).update(0., observations(corners))
        self.assertFalse(limited.estimated_mask.any())
        points = np.array([[48., 48.], [80., 48.], [80., 80.], [48., 80.], [64., 50.], [64., 78.]])
        result = TrackedVelocityField(labels, cell=16, radius_px=180.).update(0., observations(points))
        self.assertTrue(result.estimated_mask[3, 3])  # query (56,56), inside hull
        self.assertFalse(result.estimated_mask[0, 0])  # query (8,8), within radius but outside hull
        self.assertEqual(int(result.reason[0, 0]), 5)

    def test_manual_parts_do_not_mix_opposite_translations(self):
        labels = np.zeros((128, 128), np.int16)
        labels[:, 64:] = 1
        left = np.array([[16., 16.], [48., 16.], [48., 112.], [16., 112.]])
        right = left + [64., 0.]
        rows = observations(left, offset=(5., 1.)) + observations(right, offset=(-10., 3.), ids=range(4, 8))
        model = TrackedVelocityField(labels, cell=16, radius_px=180.)
        result = model.update(0., rows)
        self.assertTrue((result.estimated_mask & (result.grid_part == 0)).any())
        self.assertTrue((result.estimated_mask & (result.grid_part == 1)).any())
        for part, expected in [(0, [5., 1.]), (1, [-10., 3.])]:
            selected = result.estimated_mask & (result.grid_part == part)
            np.testing.assert_allclose(result.grid_velocity_px_s[selected], np.broadcast_to(expected, result.grid_velocity_px_s[selected].shape), atol=1e-11)

    def test_holes_and_line_of_sight_block_a_bridge_inside_one_connected_part(self):
        labels = np.zeros((128, 128), np.int16)
        labels[32:96, 60:84] = -1
        points = np.array([[40., 40.], [40., 88.], [104., 40.], [104., 88.]])
        model = TrackedVelocityField(labels, cell=16, radius_px=180.)
        result = model.update(0., observations(points, offset=(8., 0.)))
        self.assertFalse(result.estimated_mask[3, 3])  # (56,56): far-side observations hidden by hole
        self.assertFalse(result.estimated_mask[3, 4])  # (72,56): inside the hole
        self.assertGreater(result.diagnostics['line_of_sight_rejected_candidates'], 0)
        left = np.array([[20., 20.], [52., 20.], [20., 108.], [52., 108.], [36., 44.], [36., 84.]])
        rows = observations(left, offset=(5., 0.)) + observations(points[2:], offset=(100., -20.), ids=[20, 21])
        result = model.update(.1, observations=None)
        model.reset()
        result = model.update(0., rows)
        selected = result.estimated_mask & (model.grid_points_xy[..., 0] < 60)
        self.assertTrue(selected.any())
        np.testing.assert_allclose(result.grid_velocity_px_s[selected], np.broadcast_to([5., 0.], result.grid_velocity_px_s[selected].shape), atol=1e-11)
        self.assertFalse(result.estimated_mask[3, 4])

    def test_input_geometry_is_not_modified_and_declared_wrong_part_is_rejected(self):
        labels = np.zeros((128, 128), np.int16)
        original = labels.copy()
        rows = observations()
        rows[0] = TrackVelocityObservation(0, 0., POINTS[0], (0., 0.), part=2)
        model = TrackedVelocityField(labels, cell=16, radius_px=160.)
        result = model.update(0., rows)
        np.testing.assert_array_equal(labels, original)
        self.assertEqual(result.diagnostics['rejected_rows']['declared_part_mismatch'], 1)


class CausalityTests(unittest.TestCase):
    def model(self):
        return TrackedVelocityField(np.zeros((128, 128), np.int16), cell=16, radius_px=120.)

    def test_hold_is_bounded_and_original_timestamp_cannot_be_refreshed_by_repetition(self):
        model = self.model()
        rows = observations(t=1., offset=(4., -1.))
        fresh = model.update(1., rows)
        held = model.update(1.2)
        np.testing.assert_array_equal(fresh.estimated_mask, held.estimated_mask)
        np.testing.assert_allclose(fresh.grid_velocity_px_s, held.grid_velocity_px_s, equal_nan=True)
        self.assertTrue((held.confidence[held.estimated_mask] < fresh.confidence[fresh.estimated_mask]).all())
        self.assertAlmostEqual(held.age_s, .2)
        stale = model.update(1.41)
        self.assertFalse(stale.estimated_mask.any())
        repeated_old = model.update(1.5, rows)
        self.assertFalse(repeated_old.estimated_mask.any())
        self.assertAlmostEqual(repeated_old.age_s, .5)
        self.assertEqual(repeated_old.diagnostics['stored_spatial_track_count'], len(rows))

    def test_hold_reuses_spatial_fit_and_result_mutations_cannot_poison_cache(self):
        model = self.model()
        initial = model.update(1., observations(t=1., offset=(5., -3.)))
        expected = initial.grid_velocity_px_s.copy()
        initial.grid_velocity_px_s[:] = 9999.
        initial.confidence[:] = 0.
        initial.diagnostics['estimated_cells'] = -9999
        with patch.object(model, '_line_of_sight', side_effect=AssertionError('hold reran LOS')), \
                patch('tracked_velocity_field.np.linalg.lstsq', side_effect=AssertionError('hold reran fit')):
            held = model.update(1.1)
            np.testing.assert_allclose(held.grid_velocity_px_s, expected, equal_nan=True)
            self.assertTrue(held.diagnostics['reused_spatial_fit'])
            self.assertAlmostEqual(held.age_s, .1)
            self.assertGreater(held.diagnostics['estimated_cells'], 0)
            confidence = held.confidence.copy()
            held.grid_velocity_px_s[:] = -9999.
            held.confidence[:] = 0.
            again = model.update(1.2)
            np.testing.assert_allclose(again.grid_velocity_px_s, expected, equal_nan=True)
            self.assertTrue((again.confidence[again.estimated_mask] < confidence[again.estimated_mask]).all())
            self.assertTrue((again.confidence[again.estimated_mask] > 0).all())
            expired = model.update(1.41)
            self.assertFalse(expired.estimated_mask.any())
            self.assertIsNone(model._cached_spatial_result)

    def test_fresh_empty_or_missing_tracks_clear_previous_geometry(self):
        model = self.model()
        self.assertTrue(model.update(0., observations()).estimated_mask.any())
        cleared = model.update(.1, [])
        self.assertFalse(cleared.estimated_mask.any())
        self.assertEqual(cleared.diagnostics['stored_spatial_track_count'], 0)
        self.assertFalse(model.update(.2).estimated_mask.any())
        self.assertTrue(model.update(.3, observations(t=.3)).estimated_mask.any())
        missing = model.update(.35, observations(POINTS[:3], t=.35))
        self.assertFalse(missing.estimated_mask.any())
        self.assertEqual(missing.diagnostics['stored_spatial_track_count'], 3)

    def test_duplicate_track_has_one_vote_and_history_is_not_spatial_support(self):
        rows = observations(offset=(3., 2.))
        plain = self.model().update(0., rows)
        duplicate = self.model().update(0., rows + rows[:4] + rows[:4])
        np.testing.assert_array_equal(plain.estimated_mask, duplicate.estimated_mask)
        np.testing.assert_allclose(plain.grid_velocity_px_s, duplicate.grid_velocity_px_s, equal_nan=True)
        np.testing.assert_allclose(plain.effective_sample_size, duplicate.effective_sample_size, equal_nan=True)
        self.assertEqual(duplicate.diagnostics['stored_spatial_track_count'], len(rows))
        self.assertEqual(duplicate.diagnostics['rejected_rows']['duplicate_track'], 8)
        model = self.model()
        history = []
        for i in range(4):
            row = TrackVelocityObservation(i, i / 10, POINTS[i], (1., 0.))
            history.append(row)
        result = model.update(.3, history)
        self.assertFalse(result.estimated_mask.any())
        self.assertEqual(result.diagnostics['stored_spatial_track_count'], 1)
        self.assertEqual(result.diagnostics['rejected_rows']['older_cohort'], 3)

    def test_future_and_out_of_order_queries_require_explicit_reset(self):
        model = self.model()
        with self.assertRaisesRegex(ValueError, 'Future'):
            model.update(0., observations(t=.01))
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            model.update(0., observations(t=-.01))
        model.update(1., observations(t=1.))
        with self.assertRaisesRegex(ValueError, 'backwards'):
            model.update(.9)
        model.reset()
        self.assertTrue(model.update(0., observations()).estimated_mask.any())

    def test_warm_or_nonfinite_velocities_are_unknown_not_stationary_zero(self):
        model = self.model()
        invalid = [TrackVelocityObservation(i, 0., p, (0., 0.), velocity_valid=False) for i, p in enumerate(POINTS)]
        result = model.update(0., invalid)
        self.assertFalse(result.estimated_mask.any())
        self.assertTrue(np.isnan(result.grid_velocity_px_s).all())
        invalid = [TrackVelocityObservation(i, .1, p, (np.nan, 0.)) for i, p in enumerate(POINTS)]
        self.assertFalse(model.update(.1, invalid).estimated_mask.any())

    def test_metadata_is_finite_json_and_does_not_claim_measured_support(self):
        metadata = self.model().metadata()
        json.dumps(metadata, allow_nan=False)
        self.assertTrue(metadata['confidence_uncalibrated'])
        self.assertEqual(metadata['field_quantity'], 'conditional_vehicle_velocity_v')
        self.assertFalse(metadata['raw_observation_support_or_occupancy_modified'])
        self.assertFalse(metadata['event_labels_used'])


if __name__ == '__main__':
    unittest.main()
