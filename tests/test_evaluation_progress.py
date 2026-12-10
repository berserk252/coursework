import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation_progress import inspect


class ExecutionPriorityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rows = []
        for index in range(22):
            name = f'control{index}.mp4'
            row = dict(id=f'control{index}', filename=name, width=100, height=80,
                       duration_s=10., label_hint='normal_candidate')
            for field, suffix in [('road_annotation', 'road'), ('event_annotation', 'event'),
                                  ('exclusion_annotation', 'excluded')]:
                row[field] = str(self.root / f'{index}_{suffix}.json')
            base = dict(video=name, frame_size=[100, 80], reviewed=True)
            Path(row['road_annotation']).write_text(json.dumps(dict(base, parts=[
                dict(name='road', points=[[.1, .1], [.9, .1], [.9, .9], [.1, .9]])])))
            Path(row['event_annotation']).write_text(json.dumps(dict(base, schema_version=1, events=[])))
            self.rows.append(row)
        (self.root / 'dataset.json').write_text(json.dumps(dict(videos=self.rows)))
        self.registry = dict(stages=[dict(id=2, status='skipped'),
                                     dict(id=7, status_ru='Подготовка', training_status='preparing')],
                             execution_policy=dict(classifier_submission_before_detector_runs=True))
        self.save_registry()

    def save_registry(self):
        (self.root / 'этапы.json').write_text(json.dumps(self.registry))

    def test_user_priority_waits_for_actual_training_submission(self):
        self.assertEqual(inspect(self.root)['next_stage'], 7)
        self.registry['stages'][1]['training_status'] = 'submitted'
        self.save_registry()
        self.assertEqual(inspect(self.root)['next_stage'], 5)
        self.registry['stages'][1]['training_status'] = 'failed'
        self.save_registry()
        self.assertEqual(inspect(self.root)['next_stage'], 7)

    def test_priority_never_skips_missing_annotation(self):
        Path(self.rows[0]['road_annotation']).unlink()
        self.assertEqual(inspect(self.root)['next_stage'], 1)

    def test_existing_default_order_is_preserved_without_user_override(self):
        self.registry.pop('execution_policy')
        self.save_registry()
        self.assertEqual(inspect(self.root)['next_stage'], 5)


if __name__ == '__main__':
    unittest.main()
