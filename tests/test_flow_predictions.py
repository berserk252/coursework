"""Source-frame export and sparse-velocity unknown/zero integration checks."""
import contextlib
import csv
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flow_polygons
from evaluate_accidents import Video, load_predictions
from flow_canvas import Text
from divergence_curl import DivCurl
from flow_filters import CleanFlow
from flow_holes import Hole, HoleDetector
from flow_stats import SpeedMeter


def clean(shape, support=True, moving=False):
    vectors = np.zeros((*shape, 2), np.float32)
    motion = np.full(shape, moving, bool)
    vectors[..., 0] = motion
    result = CleanFlow(vectors, motion.astype(np.float32), motion.astype(np.float32),
                       motion, np.ones(shape, np.float32))
    result.support = np.full(shape, support, bool)
    return result


class PredictionTests(unittest.TestCase):
    def test_only_active_incidents_export_boxes_in_original_uncropped_domain(self):
        mask = np.ones((48, 64), bool)
        active = SimpleNamespace(incident=True, bg_match=False, mask=mask)
        quiet = SimpleNamespace(incident=False, bg_match=False, mask=mask)
        empty = SimpleNamespace(incident=True, bg_match=True, mask=mask)
        row = flow_polygons.prediction_row('video', 1, 30., [active, quiet, empty], (65, 49))
        self.assertEqual(row['time_s'], 1 / 30.)
        self.assertIs(row['incident'], True)
        np.testing.assert_allclose(row['boxes_xyxy_norm'], [[0., 0., 64 / 65, 48 / 49]])
        self.assertEqual(flow_polygons.prediction_row('video', 0, 30., [], (65, 49))['boxes_xyxy_norm'], [])

    def source_fixture(self, directory):
        root = Path(directory)
        video = root / 'source.mp4'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 29.97, (320, 240))
        self.assertTrue(writer.isOpened())
        rng = np.random.default_rng(100)
        frame = rng.integers(30, 220, (240, 320, 3), dtype=np.uint8)
        for _ in range(7):
            writer.write(frame)
        writer.release()
        road = root / 'manual.json'
        road.write_text(json.dumps(dict(video=video.name, frame_size=[320, 240], reviewed=True,
            parts=[dict(name='road', points=[[0, 0], [.5, 0], [.5, 1], [0, 1]])])))
        args = SimpleNamespace(profile='standard', road_mode='manual', road_annotation=str(road),
            parts_dir=directory, seconds=0., max_width=320, egomotion=0, cell=24, memory=.9,
            bg=0, outputs_set={'combined'}, outputs='combined', snapshot_times='', bg_diff_frac=.25,
            edges=0, include_frame_zero=1, video_id='manifest_id',
            predictions_jsonl=str(root / 'manifest_id.jsonl'), velocity_source='farneback')
        return root, video, args

    def test_actual_video_manual_road_complete_jsonl_and_frame_zero_visualization(self):
        with TemporaryDirectory() as directory:
            root, video, args = self.source_fixture(directory)
            before = set(sys.modules)
            with patch.object(flow_polygons, 'scene_plans', side_effect=AssertionError('manual must not infer road')), \
                    contextlib.redirect_stdout(io.StringIO()):
                flow_polygons.process(str(video), str(root / 'out'), '.', args, Text())
            added = set(sys.modules) - before
            self.assertFalse(any(name.split('.')[0] in {'torch', 'ultralytics'} for name in added))
            capture = cv2.VideoCapture(str(video))
            fps = capture.get(cv2.CAP_PROP_FPS)
            capture.release()
            rows = [json.loads(line) for line in Path(args.predictions_jsonl).read_text().splitlines()]
            self.assertEqual([row['frame'] for row in rows], list(range(7)))
            self.assertEqual(rows[0], dict(video_id='manifest_id', frame=0, time_s=0., incident=False, boxes_xyxy_norm=[]))
            self.assertEqual(rows[1]['time_s'], 1 / fps)
            descriptor = Video('manifest_id', video.name, 320, 240, fps, 7, 7 / fps, None)
            loaded = load_predictions(Path(args.predictions_jsonl), [descriptor])
            self.assertEqual(loaded.counts['manifest_id'], 7)
            self.assertFalse(loaded.issues)
            output = cv2.VideoCapture(str(root / 'out/combined/source.mp4'))
            self.assertEqual(round(output.get(cv2.CAP_PROP_FRAME_COUNT)), 7)
            output.release()
            stats = list(csv.DictReader(io.StringIO((root / 'out/stats/source.csv').read_text())))
            self.assertEqual(len(stats), 6)
            self.assertTrue(all(row['road_mode'] == 'manual' for row in stats))
            self.assertTrue(all(int(row['road_area_px']) < 320 * 240 for row in stats))

    def test_yolo_branch_primes_original_frame_and_preserves_zero_and_odd_resize(self):
        calls = []

        class Source:
            def __init__(self, fps, scale, **kwargs):
                self.scale = scale
                calls.append(('init', scale))

            def update(self, frame, t, **kwargs):
                calls.append(('update', t, frame.shape, kwargs['inference_frame'].shape))
                current = clean(frame.shape[:2])
                current.road_w = kwargs['road_mask'].astype(np.float32)
                return SimpleNamespace(clean=current, support=current.support,
                    object_speeds_px_s=[0.], part_speeds_px_s={0: 0.}, mean_speed_px_s=0.,
                    median_speed_px_s=0., observed=True, track_rows=[])

        module = SimpleNamespace(YoloVelocitySource=Source, VELOCITY_TRACK_FIELDS=('frame',))
        with TemporaryDirectory() as directory:
            root, video, args = self.source_fixture(directory)
            args.velocity_source, args.max_width, args.outputs_set = 'yolo_tracks', 65, set()
            args.yolo_model, args.yolo_seg_model, args.yolo_hz, args.yolo_imgsz = 'custom', 'seg', 4., 1280
            args.yolo_tracks_csv = str(root / 'tracks.csv')
            with patch.dict(sys.modules, {'yolo_velocity_source': module}), \
                    patch.object(flow_polygons.cv2, 'calcOpticalFlowFarneback', side_effect=AssertionError('YOLO must replace Farneback')), \
                    contextlib.redirect_stdout(io.StringIO()):
                flow_polygons.process(str(video), str(root / 'out'), '.', args, Text())
            np.testing.assert_allclose(calls[0][1], [65 / 320, 49 / 240])
            self.assertEqual(calls[1], ('update', 0., (48, 64, 3), (240, 320, 3)))
            self.assertEqual(sum(item[0] == 'update' for item in calls), 7)
            stats = list(csv.DictReader(io.StringIO((root / 'out/stats/source.csv').read_text())))
            self.assertTrue(all(float(row['object_speed_median_px_s']) == 0 for row in stats))
            self.assertTrue(all(float(row['speed_px_s']) == 0 for row in stats))
            self.assertEqual(len(Path(args.predictions_jsonl).read_text().splitlines()), 7)

    def test_affine_yolo_field_has_finite_derivatives_without_expanding_raw_support(self):
        sources = []

        class Source:
            def __init__(self, *args, **kwargs):
                pass

            def update(self, frame, t, **kwargs):
                current = clean(frame.shape[:2], support=False)
                current.road_w = kwargs['road_mask'].astype(np.float32)
                current.velocity_px_s = np.full((*frame.shape[:2], 2), np.nan)
                rows = []
                for identity, (x, y) in enumerate(((40, 40), (100, 40), (40, 100), (100, 100))):
                    current.support[y, x] = True
                    current.velocity_px_s[y, x] = [.01 * x, .01 * y]
                    rows.append(dict(track_id=identity, time_s=t, velocity_valid=True,
                        fresh_observation=True, confidence=1., part=0, support_area_px=1,
                        x1_source_px=x - 1, x2_source_px=x + 1,
                        y1_source_px=y - 1, y2_source_px=y + 1,
                        vx_px_s=.01 * x, vy_px_s=.01 * y))
                sources.append(current)
                return SimpleNamespace(clean=current, support=current.support, vehicles=[],
                    object_speeds_px_s=[1.], part_speeds_px_s={0: 1.}, mean_speed_px_s=1.,
                    median_speed_px_s=1., observed=True, track_rows=rows)

        module = SimpleNamespace(YoloVelocitySource=Source, VELOCITY_TRACK_FIELDS=('frame',))
        with TemporaryDirectory() as directory:
            root, video, args = self.source_fixture(directory)
            args.velocity_source = 'yolo_tracks'
            args.yolo_model, args.yolo_seg_model, args.yolo_hz, args.yolo_imgsz = 'custom', 'seg', 4., 1280
            with patch.dict(sys.modules, {'yolo_velocity_source': module}), \
                    patch.object(flow_polygons.cv2, 'calcOpticalFlowFarneback', side_effect=AssertionError('YOLO must replace Farneback')), \
                    contextlib.redirect_stdout(io.StringIO()):
                flow_polygons.process(str(video), str(root / 'out'), '.', args, Text())
            stats = list(csv.DictReader(io.StringIO((root / 'out/stats/source.csv').read_text())))
            self.assertTrue(all(row['field_quantity'] == 'conditional_velocity_v' for row in stats))
            self.assertTrue(all(int(row['field_estimated_cells']) > 0 for row in stats))
            np.testing.assert_allclose([float(row['div_mean_per_s']) for row in stats], .02, atol=1e-6)
            self.assertTrue(all(int(item.support.sum()) == 4 for item in sources))
            self.assertTrue(all(float(row['velocity_support_fraction']) < .001 for row in stats))
            output = cv2.VideoCapture(str(root / 'out/combined/source.mp4'))
            self.assertEqual(round(output.get(cv2.CAP_PROP_FRAME_COUNT)), 7)
            output.release()
            self.assertEqual(len(Path(args.predictions_jsonl).read_text().splitlines()), 7)


class SparseSupportTests(unittest.TestCase):
    def test_output_geometry_does_not_bridge_unknown_velocity_pixels(self):
        mask = np.ones((36, 60), bool)
        support = mask.copy()
        support[:, 30:] = False
        hole = Hole(1, 0, np.ones((3, 5), bool), [], mask=mask, incident=True)
        regions = flow_polygons.supported_regions([hole], support)
        self.assertEqual(len(regions), 1)
        self.assertFalse(regions[0].mask[:, 30:].any())
        self.assertEqual(regions[0].area_px, 36 * 30)
        self.assertEqual(flow_polygons.supported_regions([hole], np.zeros_like(support)), [])

    def test_unknown_neighbors_do_not_become_measured_zero_derivatives(self):
        current = clean((240, 320), support=False, moving=True)
        field = DivCurl(cell=12, memory=0., fps=30.)
        field.update(current)
        self.assertIsNone(flow_polygons.restrict_sparse_derivatives(field, current.support))
        self.assertFalse(field.active.any())
        self.assertTrue(math.isnan(field.stats['div_mean']))
        current.support[:] = True
        field.update(current)
        supported_div = flow_polygons.restrict_sparse_derivatives(field, current.support)
        self.assertIsNotNone(supported_div)
        self.assertTrue(np.isfinite(supported_div).any())
        self.assertTrue(np.isnan(supported_div).any())

    def test_unknown_pauses_idle_but_observed_zero_advances_it(self):
        shape = (36, 60)
        detector = HoleDetector(10., np.zeros(shape, np.int16), fill_px=0, soft_grow=False)
        detector.update(clean(shape), 0.)
        detector.last_move[:] = 0.
        detector.still_since[:] = 0.
        detector.passes[:] = 3
        for frame in range(1, 101):
            state = detector.update(clean(shape, support=False), frame / 10.)
            self.assertFalse(state.holes)
            self.assertEqual(detector.gate_stats['candidate_cells'], 0)
        np.testing.assert_allclose(detector.last_move, 10.)
        detector.update(clean(shape), 10.1)
        np.testing.assert_allclose(detector.last_move, 10.1)
        detector.update(clean(shape), 10.2)
        np.testing.assert_allclose(10.2 - detector.last_move, .1)

    def test_speed_meter_distinguishes_supported_zero_from_missing_objects(self):
        current = clean((36, 60))
        meter = SpeedMeter(10., strict_road=True)
        meter.update(current, 0., object_speeds_px_s=[0., 0.])
        self.assertEqual(meter.v_frame, 0.)
        self.assertEqual(meter.v, 0.)
        meter.update(current, .1, object_speeds_px_s=[])
        self.assertTrue(math.isnan(meter.v_frame))
        self.assertTrue(math.isnan(meter.v))


if __name__ == '__main__':
    unittest.main()
