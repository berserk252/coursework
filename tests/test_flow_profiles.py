"""Profiles preserve legacy timing and carry the actual thresholds through verification."""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bg_model import BackgroundModel
import flow_polygons
from flow_profiles import (add_profile_arguments, apply_profile, parameters_from_settings,
                           profile_parameters)
from foreground_objects import ForegroundObjects
import run_polygons_dataset as dataset
from road_parts import RoadParts


def parsed(*options):
    parser = argparse.ArgumentParser()
    add_profile_arguments(parser)
    return apply_profile(parser.parse_args(options))


class ProfileTests(unittest.TestCase):
    def test_standard_and_legacy_namespaces_keep_original_defaults(self):
        expected = {'profile': 'standard', 'road_seconds': 10., 'bg_delay_s': 12., 'incident_s': 20.}
        self.assertEqual(profile_parameters(parsed()), expected)
        self.assertEqual(profile_parameters(SimpleNamespace()), expected)
        self.assertEqual(parameters_from_settings(['--road_seconds', '10', '--incident_s', '20', '--bg', '1']), expected)

    def test_short_profile_keeps_two_second_object_confirmation(self):
        args = parsed('--profile', 'short_accidents')
        self.assertEqual(profile_parameters(args), {'profile': 'short_accidents',
                         'road_seconds': 10., 'bg_delay_s': 4., 'incident_s': 6.})
        self.assertEqual(ForegroundObjects((8, 8), 10).confirm_s, 2.)

    def test_explicit_values_win_regardless_of_option_order_and_survive_manifest_settings(self):
        overrides = ('--road_seconds', '5', '--bg_delay_s', '3', '--incident_s', '8')
        for options in (('--profile', 'short_accidents', *overrides),
                        (*overrides, '--profile', 'short_accidents')):
            with self.subTest(options=options):
                args = parsed(*options)
                expected = {'profile': 'short_accidents', 'road_seconds': 5., 'bg_delay_s': 3., 'incident_s': 8.}
                self.assertEqual(profile_parameters(args), expected)
                self.assertEqual(parameters_from_settings(dataset.settings_for(args)), expected)

    def test_invalid_temporal_thresholds_cannot_disable_checks(self):
        for flag in ('--road_seconds', '--bg_delay_s', '--incident_s'):
            for value in ('0', '-1', 'nan', 'inf'):
                with self.subTest(flag=flag, value=value), self.assertRaises(ValueError):
                    parsed(flag, value)

    def test_background_delay_is_reapplied_after_scene_change(self):
        frame = np.zeros((48, 64, 3), np.uint8)
        parts = RoadParts([{'name': 'road', 'points': [[0, 0], [1, 0], [1, 1], [0, 1]]}])
        for profile, delay in (('standard', 12.), ('short_accidents', 4.)):
            with self.subTest(profile=profile), TemporaryDirectory() as directory:
                args = SimpleNamespace(profile=profile, parts_dir=directory, road_mode='auto',
                                       seconds=0, max_width=64, egomotion=1, cell=24, memory=.9,
                                       bg=1, outputs_set=set(), snapshot_times='', bg_diff_frac=.25)
                capture = Mock()
                capture.get.return_value = 10.
                capture.read.side_effect = [(True, frame.copy()), (True, frame.copy()), (False, None)]
                guard = Mock()
                guard.update.side_effect = [(False, True), (True, False)]
                with patch.object(flow_polygons, 'scene_plans', return_value=[(0, parts, {}), (1, parts, {})]), \
                     patch.object(flow_polygons.cv2, 'VideoCapture', return_value=capture), \
                     patch.object(flow_polygons, 'SceneGuard', return_value=guard), \
                     patch.object(flow_polygons, 'BackgroundModel', wraps=BackgroundModel) as backgrounds, \
                     patch.object(flow_polygons.cv2, 'calcOpticalFlowFarneback', return_value=np.zeros((48, 64, 2), np.float32)), \
                     contextlib.redirect_stdout(io.StringIO()):
                    flow_polygons.process('fixture.mp4', directory, '.', args, Mock())
                self.assertEqual(backgrounds.call_count, 2)
                self.assertEqual([call.kwargs['delay_s'] for call in backgrounds.call_args_list], [delay, delay])
                capture.release.assert_called_once()


class VerificationThresholdTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.item = {'key': 'video', 'rel': '.', 'stem': 'video', 'pairs': 1,
                     'width': 8, 'height': 8, 'fps': .1, 'snapshots': [1]}
        self.artifacts = dataset.paths(self.root, self.item)
        for name, path in self.artifacts.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            if name in dataset.KINDS:
                path.write_bytes(b'verifier fixture; capture is mocked')
        self.table('stats', {'frame': 1, 'time_s': 10, 'road_mode': 'auto', 'holes': 1,
                             'incident': 1, 'cut': 0})
        fields = {'frame': 1}
        for scope in ('hole', 'rest', 'part1', 'part1_hole'):
            for value in ('div_per_s', 'rot_per_s', 'rot_abs_per_s', 'cells'):
                fields[scope + '_' + value] = 0
        self.table('field_stats', fields)
        self.table('holes', {'incident': 1, 'bg_valid': 1, 'bg_match': 0, 'kind': 'flow_gap'})
        calibration = self.root / 'auto_road/video/calibration.json'
        calibration.parent.mkdir(parents=True)
        calibration.write_text(json.dumps([{'parts': 1}]))
        self.diagnostic = self.root / 'diagnostics/video/000001.npz'
        self.diagnostic.parent.mkdir(parents=True)

    def table(self, name, row):
        with self.artifacts[name].open('w') as stream:
            writer = csv.DictWriter(stream, list(row))
            writer.writeheader()
            writer.writerow(row)

    def verify(self, age, proof, manifest=None):
        proof = dict(flow_only=True, debug_masks=True, **proof)
        (self.root / 'flow_only_proof.json').write_text(json.dumps(proof))
        mask = np.ones((8, 8), bool)
        np.savez(self.diagnostic, hole_masks=mask[None], hole_incident=[True],
                 labels=np.zeros((8, 8), np.int8), hole_observed_s=[age],
                 hole_anchors=mask[None], known=mask, foreground=mask)

        def capture(path):
            size = 16 if Path(path).parent.name == 'combined' else 8
            video = Mock()
            video.get.return_value = .1
            video.read.side_effect = [(True, np.zeros((size, size, 3), np.uint8)), (False, None)]
            return video

        with patch.object(dataset.cv2, 'VideoCapture', side_effect=capture):
            return dataset.verify(self.root, self.item, manifest)

    def test_short_threshold_accepts_seven_seconds_but_rejects_under_six(self):
        manifest = {'settings': dataset.settings_for(parsed('--profile', 'short_accidents'))}
        self.assertEqual(self.verify(7, {'incident_s': 6}, manifest)['incident_s'], 6.)
        with self.assertRaisesRegex(ValueError, 'время наблюдения'):
            self.verify(5.9, {'incident_s': 6}, manifest)

    def test_legacy_proof_still_requires_twenty_seconds(self):
        with self.assertRaisesRegex(ValueError, 'время наблюдения'):
            self.verify(19, {})
        self.assertEqual(self.verify(20, {})['incident_s'], 20.)

    def test_explicit_manifest_threshold_and_mismatched_proof(self):
        manifest = {'settings': dataset.settings_for(parsed('--profile', 'short_accidents', '--incident_s', '8'))}
        with self.assertRaisesRegex(ValueError, 'время наблюдения'):
            self.verify(7, {'incident_s': 8}, manifest)
        self.assertEqual(self.verify(8, {'incident_s': 8}, manifest)['incident_s'], 8.)
        with self.assertRaisesRegex(ValueError, 'не совпадает'):
            self.verify(20, {'incident_s': 6}, manifest)


class PreviewProfileTests(unittest.TestCase):
    def test_preview_with_another_timing_profile_is_recomputed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit = root / 'служебные_данные'
            audit.mkdir()
            item = {'source': '/source/video.mp4', 'sha256': 'same-content',
                    'rel': '.', 'stem': 'video'}
            (audit / 'manifest.json').write_text(json.dumps({
                'source': item['source'], 'protected_files': {item['source']: {'sha256': item['sha256']}}}))
            (audit / 'no_yolo_proof.json').write_text(json.dumps({'flow_only': True}))
            for path in dataset.paths(root, item).values():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'preview fixture')
            manifest = {'reuse': str(root), 'algorithm_sha256': {},
                        'settings': dataset.settings_for(parsed('--profile', 'short_accidents'))}
            self.assertFalse(dataset.reuse_preview(item, manifest, root / 'work'))
            self.assertFalse((root / 'work').exists())
            manifest['settings'] = dataset.settings_for(parsed())
            self.assertTrue(dataset.reuse_preview(item, manifest, root / 'work'))
            proof = json.loads((root / 'work/flow_only_proof.json').read_text())
            self.assertEqual(proof['incident_s'], 20.)
            self.assertEqual(proof['parameters']['bg_delay_s'], 12.)


class ReportDateTests(unittest.TestCase):
    def test_historical_manifest_keeps_its_run_date_and_pdf_name(self):
        with patch.object(dataset, 'now', return_value='2026-11-28T12:00:00+00:00'):
            identity = dataset.report_identity({'created_utc': '2026-11-14T17:29:22+00:00'})
        self.assertEqual(identity, {'date_label': '14.11.2026',
                         'pdf_name': 'Отчёт_полный_прогон_без_YOLO_14_11_2026.pdf'})

    def test_run_date_crosses_midnight_in_yerevan(self):
        identity = dataset.report_identity({'created_utc': '2026-11-27T22:30:00Z'})
        self.assertEqual(identity, {'date_label': '28.11.2026',
                         'pdf_name': 'Отчёт_полный_прогон_без_YOLO_28_11_2026.pdf'})

    def test_missing_or_invalid_timestamp_uses_current_local_date(self):
        for manifest in ({}, {'created_utc': None}, {'created_utc': 'not-a-date'}):
            with self.subTest(manifest=manifest), patch.object(dataset, 'now', return_value='2026-11-27T22:30:00+00:00'):
                identity = dataset.report_identity(manifest)
            self.assertEqual(identity['date_label'], '28.11.2026')
            self.assertEqual(identity['pdf_name'], 'Отчёт_полный_прогон_без_YOLO_28_11_2026.pdf')


if __name__ == '__main__':
    unittest.main()
