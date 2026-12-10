"""Human review, separate geometry/GT, masks and resumable editor behavior."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from accident_annotations import (annotation_geometry, atomic_write_json,
                                  event_bbox_at, load_exclusion_mask, load_json,
                                  validate_events, validate_geometry)
from annotate_accidents import (EventEditor, SaveConfirmation, annotation_status,
                                load_manifest)


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.polygon = {"name": "Область 1", "points": [[.2, .2], [.7, .2], [.7, .8], [.2, .8]]}
        self.road = {"video": "clip.mp4", "frame_size": [100, 80], "reviewed": True,
                     "parts": [copy.deepcopy(self.polygon)]}
        self.exclusions = {"schema_version": 1, "video": "clip.mp4", "frame_size": [100, 80],
                           "reviewed": True, "regions": [copy.deepcopy(self.polygon)]}
        self.events = {"schema_version": 1, "video": "clip.mp4", "frame_size": [100, 80],
                       "reviewed": True, "events": [{"id": "event1", "start_s": 1., "end_s": 3.,
                                                                  "bbox_xyxy_norm": [.2, .3, .5, .7]}]}
        self.row = {"id": "clip", "filename": "clip.mp4", "source": str(self.directory / "clip.mp4"),
                    "width": 100, "height": 80, "fps": 10., "frames": 100, "duration_s": 10.,
                    "road_annotation": str(self.directory / "road.json"),
                    "exclusion_annotation": str(self.directory / "excluded.json"),
                    "event_annotation": str(self.directory / "events.json")}

    def write(self, name, data):
        path = self.directory / name
        atomic_write_json(path, data)
        return path

    def test_one_road_is_valid_and_backward_compatible(self):
        path = self.write("road.json", self.road)
        self.assertEqual(annotation_geometry(path), self.road)
        from road_parts import RoadParts
        loaded = RoadParts.load(str(path))
        self.assertEqual(len(loaded), 1)
        self.assertGreater((loaded.label_map(100, 80) >= 0).sum(), 0)

    def test_empty_reviewed_exclusions_are_valid(self):
        self.exclusions["regions"] = []
        mask = load_exclusion_mask(self.write("excluded.json", self.exclusions), 100, 80)
        self.assertEqual(mask.dtype, np.bool_)
        self.assertEqual(mask.shape, (80, 100))
        self.assertFalse(mask.any())

    def test_exclusion_mask_true_inside_and_false_outside_at_multiple_sizes(self):
        path = self.write("excluded.json", self.exclusions)
        for width, height in [(100, 80), (200, 160)]:
            mask = load_exclusion_mask(path, width, height)
            self.assertTrue(mask[int(height * .4), int(width * .4)])
            self.assertFalse(mask[0, 0])
            self.assertFalse(mask[-1, -1])

    def test_none_mask_is_optional_but_explicit_missing_path_fails(self):
        self.assertFalse(load_exclusion_mask(None, 20, 10).any())
        with self.assertRaises(FileNotFoundError):
            load_exclusion_mask(self.directory / "missing.json", 20, 10)

    def test_unreviewed_files_are_pending_and_cannot_be_analysis_geometry(self):
        for reviewed in (False, None):
            data = copy.deepcopy(self.road)
            if reviewed is None:
                data.pop("reviewed")
            else:
                data["reviewed"] = reviewed
            path = self.write("road.json", data)
            self.assertFalse(annotation_status(self.row, "roads")[0])
            with self.assertRaises(ValueError):
                annotation_geometry(path)
            validate_geometry(data, require_reviewed=False)

    def test_geometry_rejects_event_gt_and_cross_type_files(self):
        with self.assertRaises(ValueError):
            annotation_geometry(self.write("events.json", self.events))
        with self.assertRaises(ValueError):
            load_exclusion_mask(self.write("road.json", self.road), 100, 80)
        mixed = dict(self.road, regions=[])
        with self.assertRaises(ValueError):
            validate_geometry(mixed)

    def test_geometry_rejects_nonfinite_out_of_bounds_and_degenerate_polygons(self):
        for points in ([[[0, 0], [float("nan"), 0], [1, 1]]],
                       [[[0, 0], [float("inf"), 0], [1, 1]]],
                       [[[-.1, 0], [1, 0], [1, 1]]],
                       [[[0, 0], [1.1, 0], [1, 1]]],
                       [[[0, 0], [.5, .5], [1, 1]]],
                       [[[0, 0], [1, 1]]]):
            with self.subTest(points=points):
                data = copy.deepcopy(self.road)
                data["parts"][0]["points"] = points[0]
                with self.assertRaises(ValueError):
                    validate_geometry(data)

    def test_geometry_rejects_empty_roads_but_allows_normalized_edges(self):
        data = copy.deepcopy(self.road)
        data["parts"] = []
        with self.assertRaises(ValueError):
            validate_geometry(data)
        data["parts"] = [{"name": "весь кадр", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}]
        validate_geometry(data)

    def test_event_intervals_and_boxes_are_strictly_ordered_finite_and_bounded(self):
        validate_events(self.events, duration_s=10.)
        invalid = [dict(start_s=-1), dict(start_s=3.), dict(end_s=float("inf")),
                   dict(end_s=11.), dict(bbox_xyxy_norm=[.2, .3, .1, .5]),
                   dict(bbox_xyxy_norm=[0, 0, 1, 1.1]),
                   dict(bbox_xyxy_norm=[0, float("nan"), 1, 1]), dict(bbox_xyxy_norm=None)]
        for changes in invalid:
            with self.subTest(changes=changes):
                data = copy.deepcopy(self.events)
                data["events"][0].update(changes)
                with self.assertRaises(ValueError):
                    validate_events(data, duration_s=10.)

    def test_duplicate_event_ids_fail_and_reviewed_empty_is_valid(self):
        data = copy.deepcopy(self.events)
        data["events"].append(copy.deepcopy(data["events"][0]))
        with self.assertRaises(ValueError):
            validate_events(data)
        data["events"] = []
        validate_events(data, duration_s=10.)
        data["reviewed"] = False
        with self.assertRaises(ValueError):
            validate_events(data)

    def test_event_bbox_interpolates_at_source_time_and_clamps_without_mutation(self):
        event = self.events["events"][0]
        event["bbox_keyframes"] = [
            {"time_s": 1., "bbox_xyxy_norm": [.1, .2, .3, .4]},
            {"time_s": 3., "bbox_xyxy_norm": [.5, .4, .9, .8]},
        ]
        validate_events(self.events, duration_s=10.)
        for got, expected in zip(event_bbox_at(event, 2.), [.3, .3, .6, .6]):
            self.assertAlmostEqual(got, expected)
        self.assertEqual(event_bbox_at(event, 0.), [.1, .2, .3, .4])
        self.assertEqual(event_bbox_at(event, 10.), [.5, .4, .9, .8])
        event_bbox_at(event, 0.)[0] = .99
        self.assertEqual(event["bbox_keyframes"][0]["bbox_xyxy_norm"][0], .1)
        del event["bbox_keyframes"]
        self.assertEqual(event_bbox_at(event, 2.), event["bbox_xyxy_norm"])

    def test_optional_event_fields_reject_invalid_keyframes_and_uncertainty(self):
        key = {"time_s": 2., "bbox_xyxy_norm": [.1, .2, .3, .4]}
        cases = [
            {"bbox_keyframes": []}, {"bbox_keyframes": None}, {"bbox_keyframes": [None]},
            {"bbox_keyframes": [key, key]},
            {"bbox_keyframes": [dict(key, time_s=3.), key]},
            *[{"bbox_keyframes": [dict(key, time_s=value)]}
              for value in (True, float("nan"), float("inf"), -1, .5, 3.1, 11)],
            *[{"bbox_keyframes": [dict(key, bbox_xyxy_norm=value)]}
              for value in ([0, 0, 0, 1], [0, 0, 1.1, 1], [0, 0, float("nan"), 1], None)],
            {"onset_known": 0}, {"bbox_reference_time_s": float("nan")},
            {"bbox_reference_time_s": 11.},
            *[{"start_uncertainty_s": value}
              for value in ([1.1, 1.2], [0, .9], [0, float("inf")], [0, 11], [-1, 1], [1])],
        ]
        for changed in cases:
            with self.subTest(changed=changed):
                document = copy.deepcopy(self.events)
                document["events"][0].update(changed)
                with self.assertRaises(ValueError):
                    validate_events(document, duration_s=10.)

    def test_ai_provenance_and_pre_event_uncertainty_are_preserved(self):
        self.events.update(reviewer_type="assistant", human_reviewed=False)
        self.events["events"][0].update(onset_known=False, start_uncertainty_s=[.9, 1.1],
                                         bbox_reference_time_s=2.)
        validate_events(self.events, duration_s=10.)
        loaded = load_json(self.write("events.json", self.events))
        self.assertEqual(loaded["reviewer_type"], "assistant")
        self.assertIs(loaded["human_reviewed"], False)
        for changes in ({"reviewer_type": ""}, {"reviewer_type": False}, {"human_reviewed": "false"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_events(dict(self.events, **changes), duration_s=10.)
    def test_failed_atomic_write_preserves_previous_annotation(self):
        path = self.write("road.json", self.road)
        old = path.read_bytes()
        with self.assertRaises(ValueError):
            atomic_write_json(path, {"value": float("nan")})
        self.assertEqual(path.read_bytes(), old)
        self.assertEqual(sorted(p.name for p in self.directory.iterdir()), ["road.json"])
        with patch("accident_annotations.os.replace", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                atomic_write_json(path, self.events)
        self.assertEqual(path.read_bytes(), old)
        self.assertEqual(sorted(p.name for p in self.directory.iterdir()), ["road.json"])

    def test_resume_checks_video_identity_and_reviewed_status(self):
        self.assertFalse(annotation_status(self.row, "roads")[0])
        self.write("road.json", self.road)
        self.assertTrue(annotation_status(self.row, "roads")[0])
        self.road["video"] = "other.mp4"
        self.write("road.json", self.road)
        self.assertFalse(annotation_status(self.row, "roads")[0])

    def test_manifest_rejects_colliding_annotation_paths_and_relative_paths(self):
        path = self.write("manifest.json", {"videos": [self.row]})
        self.assertEqual(load_manifest(path), [self.row])
        bad = dict(self.row, exclusion_annotation=self.row["road_annotation"])
        self.write("manifest.json", {"videos": [bad]})
        with self.assertRaises(ValueError):
            load_manifest(path)
        bad = dict(self.row, source="relative.mp4")
        self.write("manifest.json", {"videos": [bad]})
        with self.assertRaises(ValueError):
            load_manifest(path)

    def test_list_is_headless_imports_no_opencv_and_never_creates_labels(self):
        manifest = self.write("manifest.json", {"videos": [self.row]})
        # This guard fails even if cv2 is installed but accidentally imported.
        script = ("import runpy,sys; "
                  "sys.modules['cv2']=None;sys.modules['numpy']=None; "
                  f"sys.path.insert(0,{str(CODE)!r}); "
                  f"sys.argv=['annotate_accidents.py','--manifest',{str(manifest)!r},'--mode','events','--list']; "
                  "runpy.run_module('annotate_accidents',run_name='__main__')")
        env = dict(os.environ)
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
        result = subprocess.run([sys.executable, "-c", script], text=True, capture_output=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("К открытию: 1 из 1", result.stdout)
        self.assertEqual(sorted(p.name for p in self.directory.iterdir()), ["manifest.json"])

    def test_manual_save_confirmation_is_content_specific(self):
        confirmation = SaveConfirmation()
        with self.assertRaises(ValueError):
            confirmation.confirm(self.road)
        changed = dict(self.road, video="changed.mp4")
        with self.assertRaises(ValueError):
            confirmation.confirm(changed)
        confirmation.confirm(changed)

    def editor_state(self):
        # Exercise actual command handlers without constructing a Qt window.
        editor = EventEditor.__new__(EventEditor)
        editor.row = self.row
        editor.destination = Path(self.row["event_annotation"])
        editor.events = []
        editor.active = -1
        editor.index = 0
        editor.no_events = editor.dirty = editor.playing = editor.quit_armed = False
        editor.confirmation = SaveConfirmation()
        editor.status = ""
        return editor

    def test_event_editor_requires_explicit_negative_and_double_confirmation(self):
        editor = self.editor_state()
        editor._command("s")
        editor._command("s")
        self.assertFalse(editor.destination.exists())
        editor._command("0")
        editor._command("s")
        self.assertFalse(editor.destination.exists())
        self.assertEqual(editor._command("s"), "saved")
        self.assertEqual(load_json(editor.destination)["events"], [])
        self.assertTrue(annotation_status(self.row, "events")[0])

    def test_event_editor_scrubs_marks_interval_and_requires_bbox(self):
        editor = self.editor_state()
        editor._command("d")
        self.assertEqual(editor.index, 10)
        editor._command("right")
        self.assertEqual(editor.index, 11)
        editor._command("n")
        self.assertEqual(editor.events[0]["start_s"], 1.1)
        editor._command("d")
        editor._command("o")
        self.assertEqual(editor.events[0]["end_s"], 2.2)
        editor._command("s")
        editor._command("s")
        self.assertFalse(editor.destination.exists())
        editor.events[0]["bbox_xyxy_norm"] = [.1, .2, .4, .6]
        editor._command("s")
        self.assertEqual(editor._command("s"), "saved")
        self.assertEqual(load_json(editor.destination)["events"][0]["bbox_xyxy_norm"], [.1, .2, .4, .6])

    def test_event_editor_deleting_last_event_requires_negative_review_again(self):
        editor = self.editor_state()
        editor._command("n")
        editor._command("x")
        self.assertFalse(editor.no_events)
        editor._command("s")
        self.assertIn("0", editor.status)
        self.assertFalse(editor.destination.exists())

    def test_human_correction_updates_visible_keyframe_and_provenance(self):
        editor = self.editor_state()
        editor._command('n')
        editor.events[0].update(bbox_xyxy_norm=[.1, .1, .3, .3],
                                bbox_keyframes=[{'time_s': 0., 'bbox_xyxy_norm': [.1, .1, .3, .3]},
                                                {'time_s': 1., 'bbox_xyxy_norm': [.2, .2, .4, .4]}])
        editor.cv = type('MouseEvents', (), {'EVENT_LBUTTONDOWN': 1, 'EVENT_MOUSEMOVE': 0,
                                           'EVENT_LBUTTONUP': 4})
        editor.cap, editor.width, editor.dh = object(), 100, 80
        editor.drag, editor.index = None, 10
        editor.mouse(1, 30, 24)
        editor.mouse(4, 60, 48)
        self.assertEqual(len(editor.events[0]['bbox_keyframes']), 2)
        self.assertEqual(event_bbox_at(editor.events[0], 1.), [.3, .3, .6, .6])
        doc = editor._document()
        self.assertIs(doc['human_reviewed'], True)
        self.assertEqual(doc['reviewer_type'], 'human')
        self.assertEqual(doc['events'][0]['bbox_reference_time_s'], 1.)

    def test_interval_correction_clips_keyframes_and_revalidates_onset(self):
        editor = self.editor_state()
        editor.events = copy.deepcopy(self.events['events'])
        event = editor.events[0]
        event.update(onset_known=False, start_uncertainty_s=[0., 1.],
                     bbox_keyframes=[{'time_s': 1., 'bbox_xyxy_norm': [.1, .1, .3, .3]},
                                     {'time_s': 3., 'bbox_xyxy_norm': [.3, .3, .5, .5]}])
        editor.active, editor.index = 0, 20
        editor._command('i')
        validate_events(editor._document(), duration_s=self.row['duration_s'])
        self.assertEqual([k['time_s'] for k in event['bbox_keyframes']], [2., 3.])
        self.assertEqual(event['start_uncertainty_s'], [2., 2.])
        self.assertIs(event['onset_known'], True)
        self.assertAlmostEqual(event_bbox_at(event, 2.)[0], .2)


if __name__ == "__main__":
    unittest.main()
