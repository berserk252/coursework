"""Small local CSV fixtures; no models, GPU, event files or full video runs."""
import copy
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay_tracked_fields as replay


TRACK_FIELDS = ['frame', 'time_s', 'track_id', 'class', 'confidence', 'source', 'part',
    'x1_source_px', 'y1_source_px', 'x2_source_px', 'y2_source_px', 'vx_px_s', 'vy_px_s',
    'speed_px_s', 'velocity_valid', 'velocity_samples', 'fresh_observation',
    'observation_age_s', 'support_area_px', 'support_kind']


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.workspace = self.root / 'workspace'
        self.results = self.workspace / 'results'
        self.out = self.root / 'output'
        self.video_dir = self.workspace / 'исходные_видео'
        self.roads_dir = self.workspace / 'разметка/дороги'
        self.video_dir.mkdir(parents=True)
        self.roads_dir.mkdir(parents=True)
        self.source = self.video_dir / 'sample.mp4'
        self.source.write_bytes(b'source only hashed; never decoded without --snapshots')
        self.road = self.roads_dir / 'sample.json'
        replay.save(self.road, dict(video='sample.mp4', frame_size=[130, 98], reviewed=True,
            parts=[dict(name='road', points=[[0,0],[1,0],[1,1],[0,1]])]))
        self.item = dict(id='sample', filename='sample.mp4', width=130, height=98, fps=30., frames=8,
            duration_s=8/30, sha256=replay.sha(self.source), source='/unused/source/sample.mp4',
            road_annotation='/unused/roads/sample.json', road_annotation_sha256=replay.sha(self.road),
            optical_flow=dict(road_seconds=10., bg_delay_s=2.5, incident_s=4.), flow_sensitivity='sensitive',
            yolo_options=dict(hz=4., imgsz=1280), snapshot_times_s=[.027,.133,.24])
        self.job = self.results / 'yolo_vectors/jobs/sample'
        self.stats = self.job / 'stats/sample.csv'
        self.tracks = self.job / 'yolo_tracks.csv'
        settings_path = self.job / 'run_settings/sample.json'
        replay.save(settings_path, dict(source_size=[130,98], resized_size=[65,49], road_mode='manual',
            velocity_source='yolo_tracks', fps=30., video='/unused/source/sample.mp4'))
        self.write_stats()
        self.write_tracks()
        self.write_runtime()

    def write_runtime(self):
        other = copy.deepcopy(self.item)
        other.update(id='not_selected', filename='not_selected.mp4')
        self.runtime = self.results / '_run/runtime_config.json'
        replay.save(self.runtime, dict(schema_version=1, event_labels_are_detector_inputs=False,
            models=dict(custom='/nonexistent/custom.pt', seg='/nonexistent/seg.pt'),
            model_sha256=dict(custom='0'*64, seg='1'*64), videos=[self.item, other]))
        # There is deliberately no event/evaluation manifest in this fixture.

    def write_stats(self, omit=None):
        self.stats.parent.mkdir(parents=True, exist_ok=True)
        with self.stats.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, ['frame','time_s','valid','cut','velocity_observed'])
            writer.writeheader()
            for index in range(1, 8):
                if index == omit:
                    continue
                writer.writerow(dict(frame=index, time_s=f'{index/30:.3f}', valid=int(index != 7),
                    cut=int(index == 7), velocity_observed=int(index in (2,4,6))))

    def write_tracks(self, frame_zero=True):
        points = np.array([[16.,10.],[48.,10.],[48.,38.],[16.,38.]])
        matrix = np.array([[.1,.02],[-.03,.2]])
        with self.tracks.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, TRACK_FIELDS)
            writer.writeheader()
            for index in ([0,2,6] if frame_zero else [2,6]):
                for ident, point in enumerate(points):
                    velocity = matrix @ point
                    writer.writerow(dict(frame=index, time_s=f'{index/30:.3f}', track_id=ident,
                        confidence=1., part=0, velocity_valid=index>0, fresh_observation=True,
                        support_area_px=20, x1_source_px=(point[0]-2)/.5, y1_source_px=(point[1]-2)/.5,
                        x2_source_px=(point[0]+2)/.5, y2_source_px=(point[1]+2)/.5,
                        vx_px_s=velocity[0]/.5 if index else 'nan', vy_px_s=velocity[1]/.5 if index else 'nan'))

    def command(self, *extra):
        return [sys.executable, str(Path(replay.__file__)), '--workspace', str(self.workspace),
            '--results', str(self.results), '--output-dir', str(self.out), '--roads-dir', str(self.roads_dir),
            '--video-dir', str(self.video_dir), '--only', 'sample', '--workers', '1', *extra]

    def run_success(self, *extra):
        result = subprocess.run(self.command(*extra), capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return replay.load_json(self.out / 'per_video/sample.json')

    def test_safe_runtime_rejects_event_fields(self):
        self.assertEqual(len(replay.load_runtime(self.runtime)['videos']), 2)
        document = replay.load_json(self.runtime)
        document['videos'][0]['event_annotation'] = '/must_not_open.json'
        replay.save(self.runtime, document)
        with self.assertRaisesRegex(ValueError, 'runtime video keys'):
            replay.load_runtime(self.runtime)

    def test_csv_rounding_is_normalized_and_fresh_miss_comes_from_stats(self):
        stats, tracks, rounding = replay.read_replay_inputs(self.stats, self.tracks, self.item)
        self.assertEqual(stats[2]['time_s'], 2/30)
        self.assertEqual(tracks[2][0]['time_s'], 2/30)
        self.assertGreater(rounding['stats_max_absolute_rounding_s'], 0.)
        self.assertTrue(stats[4]['observed'])
        self.assertNotIn(4, tracks)  # explicit fresh empty, not a held inference
        points = replay.observed_track_points(tracks[2], (.5,.5), 2/30)
        self.assertEqual(len(points), 4)
        bad = dict(frame='2', time_s='.07')
        with self.assertRaisesRegex(ValueError, 'beyond'):
            replay.check_time(bad, self.item, 'fixture')

    def test_actual_odd_resize_geometry_is_not_the_even_crop_scale(self):
        values = replay.geometry(self.item, self.job/'run_settings/sample.json', self.road, 24)
        _, _, labels, resized, processed, scale, _ = values
        self.assertEqual(resized, (65,49))
        self.assertEqual(processed, (64,48))
        self.assertEqual(labels.shape, (48,64))
        np.testing.assert_allclose(scale, [.5,.5])

    def test_cli_complete_frame_zero_fresh_hold_empty_cut_and_provenance(self):
        report = self.run_success()
        self.assertEqual(report['frames'], 8)
        self.assertFalse(report['model_inference'])
        self.assertFalse(report['event_labels_used'])
        self.assertFalse(report['alarm_metrics_recomputed'])
        self.assertEqual(report['neural_import_guard']['neural_modules_loaded'], [])
        rows = list(csv.DictReader(io.StringIO((self.out/'per_frame/sample.csv').read_text())))
        self.assertEqual([int(row['frame']) for row in rows], list(range(8)))
        self.assertEqual(float(rows[2]['time_s']), 2/30)
        self.assertEqual(rows[0]['observation_state'], 'bootstrap')
        self.assertEqual(rows[4]['observation_state'], 'fresh')
        self.assertEqual(int(rows[4]['track_rows']), 0)
        self.assertGreater(int(rows[2]['estimated_cells']), 0)
        self.assertEqual(rows[3]['observation_state'], 'held')
        self.assertEqual(rows[3]['spatial_fit_reused'], 'True')
        self.assertAlmostEqual(float(rows[2]['div_mean_per_s']), .3)
        self.assertAlmostEqual(float(rows[2]['curl_mean_per_s']), -.05)
        self.assertEqual(int(rows[4]['estimated_cells']), 0)
        self.assertEqual(rows[4]['div_mean_per_s'], '')
        self.assertEqual(rows[7]['observation_state'], 'invalid')
        self.assertEqual(int(rows[7]['estimated_cells']), 0)
        part = json.loads(rows[2]['part_stats_json'])['0']
        self.assertAlmostEqual(part['div_mean_per_s'], .3)
        summary = replay.load_json(self.out/'replay_summary.json')
        self.assertEqual(summary['source_frames'], 8)
        self.assertEqual(summary['runtime_videos'], 2)
        self.assertFalse(summary['all_runtime_videos_replayed'])
        self.assertIn('coverage', summary['categories']['fresh'])
        source_hash = replay.sha(self.source)
        self.run_success('--resume')
        self.assertEqual(replay.sha(self.source), source_hash)

    def test_absent_initial_rows_remain_unknown_freshness(self):
        self.write_tracks(frame_zero=False)
        self.run_success()
        rows = list(csv.DictReader(io.StringIO((self.out/'per_frame/sample.csv').read_text())))
        self.assertEqual(rows[0]['velocity_observed'], '')
        self.assertEqual(rows[0]['source_valid'], '')
        self.assertEqual(int(rows[0]['estimated_cells']), 0)

    def test_missing_stats_fail_without_false_complete(self):
        self.write_stats(omit=3)
        result = subprocess.run(self.command(), capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(replay.load_json(self.out/'replay_status.json')['status'], 'failed')
        self.assertFalse((self.out/'per_video/sample.json').exists())

    def test_tampered_csv_is_not_accepted_or_silently_rewritten_on_resume(self):
        self.run_success()
        path = self.out/'per_frame/sample.csv'
        with path.open('a') as stream:
            stream.write('tamper\n')
        changed_hash = replay.sha(path)
        result = subprocess.run(self.command('--resume'), capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(replay.load_json(self.out/'replay_status.json')['status'], 'failed')
        self.assertEqual(replay.sha(path), changed_hash)

    def test_three_uniform_snapshots_decode_only_indexed_source_frames(self):
        writer = cv2.VideoWriter(str(self.source), cv2.VideoWriter_fourcc(*'mp4v'), 30., (130,98))
        self.assertTrue(writer.isOpened())
        for index in range(8):
            writer.write(np.full((98,130,3), 20+index*20, np.uint8))
        writer.release()
        self.item['sha256'] = replay.sha(self.source)
        self.write_runtime()
        report = self.run_success('--snapshots')
        self.assertEqual([snap['frame'] for snap in report['snapshots']], [1,4,7])
        self.assertTrue(all(Path(snap['path']).is_file() for snap in report['snapshots']))
        self.assertEqual(replay.sha(self.source), self.item['sha256'])


if __name__ == '__main__':
    unittest.main()
