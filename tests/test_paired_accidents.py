import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_paired_accidents import flow_settings, snapshots, validate
from flow_profiles import parameters_from_settings


def configuration():
    return {'videos': [{
        'filename': 'clip.mp4', 'source': '/tmp/paired-source.mp4', 'sha256': '0' * 64,
        'frames': 601, 'fps': 20., 'snapshot_times_s': [0., 3., 40.],
        'optical_flow': {'road_seconds': 10., 'bg_delay_s': 2.5, 'incident_s': 4.},
        'yolo_tracking': {'road_seconds': 10., 'bg_delay_s': 3., 'bg_min_s': 2.,
                          'stationary_s': 2., 'incident_s': 6., 'hz': 4., 'imgsz': 1280},
        'observation': {'crash_interval_s': [3., 4.], 'stop_start_s': 5.}
    }]}


class PairedRunTests(unittest.TestCase):
    def test_method_thresholds_remain_independent(self):
        config = validate(configuration())
        parsed = parameters_from_settings(flow_settings(config['videos'][0]))
        self.assertEqual(parsed['incident_s'], 4.)
        self.assertEqual(parsed['bg_delay_s'], 2.5)
        self.assertEqual(config['videos'][0]['yolo_tracking']['incident_s'], 6.)
        self.assertNotIn('stop_start_s', flow_settings(config['videos'][0]))

    def test_only_valid_processed_frames_are_snapshot_targets(self):
        self.assertEqual(snapshots(configuration()['videos'][0]), [1, 60, 600])

    def test_invalid_thresholds_and_output_collisions_fail_before_run(self):
        for bad in (0, -1, float('nan'), float('inf'), True):
            config = configuration()
            config['videos'][0]['optical_flow']['incident_s'] = bad
            with self.assertRaises(ValueError):
                validate(config)
        config = configuration()
        config['videos'].append(copy.deepcopy(config['videos'][0]))
        with self.assertRaises(ValueError):
            validate(config)
        config = configuration()
        config['videos'][0]['filename'] = '../escape.mp4'
        with self.assertRaises(ValueError):
            validate(config)

    def test_flow_worker_blocks_neural_import_and_records_failed_proof(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = Path(__file__).resolve().parents[1] / 'run_paired_accidents.py'
            shutil.copy2(source, root / source.name)
            (root / 'flow_polygons.py').write_text('import torch\n')
            path = root / 'config.json'
            path.write_text(json.dumps(configuration()))
            work = root / 'work'
            result = subprocess.run([
                sys.executable, str(root / source.name), '--config', str(path),
                '--out_root', str(root), '--worker', 'optical_flow',
                '--video', 'clip.mp4', '--work', str(work)], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            proof = json.loads((work / 'flow_only_proof.json').read_text())
            self.assertFalse(proof['flow_only'])
            self.assertEqual(proof['status'], 'failed')
            self.assertEqual(proof['blocked_imports'], ['torch'])
            self.assertEqual(proof['neural_modules_loaded'], [])


if __name__ == '__main__':
    unittest.main()
