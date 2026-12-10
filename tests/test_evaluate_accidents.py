import copy
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate_accidents import EvaluationError, evaluate


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.manifest_path = self.root / "manifest.json"
        self.predictions = self.root / "predictions"
        self.predictions.mkdir()
        self.manifest = {"schema_version": 1, "videos": []}

    def save_manifest(self):
        self.manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def video(self, video_id, events=(), *, width=100, height=80, frames=8, fps=2., reviewed=True):
        filename = f"{video_id}.mp4"
        annotation = self.root / f"{video_id}.events.json"
        annotation.write_text(json.dumps({
            "schema_version": 1, "video": filename, "frame_size": [width, height],
            "reviewed": reviewed, "events": list(events),
        }), encoding="utf-8")
        item = {
            "id": video_id, "filename": filename, "source": f"/unused/{filename}",
            "width": width, "height": height, "fps": fps, "frames": frames,
            "duration_s": frames / fps, "road_annotation": None, "exclusion_annotation": None,
            "event_annotation": annotation.name,
        }
        self.manifest["videos"].append(item)
        self.save_manifest()
        return item

    @staticmethod
    def event(event_id="event1", start=1., end=2., box=(.1, .1, .3, .3)):
        return {"id": event_id, "start_s": start, "end_s": end, "bbox_xyxy_norm": list(box)}

    def predict(self, video_id, alerts=None):
        item = next(item for item in self.manifest["videos"] if item["id"] == video_id)
        alerts = alerts or {}
        rows = [{"video_id": video_id, "frame": frame, "time_s": frame / item["fps"],
                 "incident": frame in alerts, "boxes_xyxy_norm": alerts.get(frame, [])}
                for frame in range(item["frames"])]
        self.write_rows(video_id, rows)
        return rows

    def write_rows(self, video_id, rows):
        path = self.predictions / f"{video_id}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def evaluate(self, **kwargs):
        return evaluate(self.manifest_path, {"method": self.predictions}, **kwargs)

    def csv_rows(self, name):
        with (self.root / "report" / name).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def test_video_confusion_matrix_and_event_delay_are_separate(self):
        for video_id in ("tp", "fp", "fn", "tn"):
            self.video(video_id, [self.event()] if video_id in ("tp", "fn") else [])
            self.predict(video_id, {3: [[.2, .2, .4, .4]]} if video_id == "tp" else {0: []} if video_id == "fp" else {})
        summary = self.evaluate(output_dir=self.root / "report")
        self.assertEqual(summary["status"], "complete")
        result = summary["methods"]["method"]
        metrics = result["video_metrics"]
        self.assertEqual({name: metrics[name] for name in ("tp", "fp", "fn", "tn")}, dict(tp=1, fp=1, fn=1, tn=1))
        self.assertEqual(metrics["precision"], .5)
        self.assertEqual(metrics["recall"], .5)
        events = result["event_metrics"]
        self.assertEqual((events["ground_truth_events"], events["detected_events"], events["missed_events"]), (2, 1, 1))
        self.assertEqual(events["delay_s"], dict(count=1, min=.5, median=.5, max=.5))
        self.assertAlmostEqual(events["center_error_norm"]["mean"], math.sqrt(.02))
        self.assertEqual(len(self.csv_rows("per_video.csv")), 4)
        by_video = {row["video_id"]: row for row in self.csv_rows("events.csv")}
        self.assertEqual(by_video["tp"]["real_start_s"], "1.0")
        self.assertEqual(by_video["tp"]["detected_start_s"], "1.5")
        self.assertEqual(by_video["fn"]["detected_start_s"], "")
        self.assertEqual(json.loads((self.root / "report" / "summary.json").read_text())["status"], "complete")

    def test_early_false_alarm_plus_missed_event_never_has_zero_delay(self):
        self.video("early", [self.event(start=2., end=3.)])
        self.predict("early", {0: [[.1, .1, .3, .3]]})
        result = self.evaluate(output_dir=self.root / "report")["methods"]["method"]
        self.assertEqual(result["video_metrics"]["tp"], 1)
        self.assertEqual(result["event_metrics"]["detected_events"], 0)
        self.assertEqual(result["event_metrics"]["missed_events"], 1)
        self.assertEqual(result["event_metrics"]["delay_s"], dict(count=0, min=None, median=None, max=None))
        self.assertEqual(result["false_alarms"]["pre_event_false_alarm_frames"], 1)
        self.assertEqual(result["false_alarms"]["false_alarm_frames_outside_events"], 1)
        row = self.csv_rows("events.csv")[0]
        self.assertEqual(row["detected_start_s"], "")
        self.assertEqual(row["delay_s"], "")

    def test_early_alarm_is_reported_even_with_later_correct_detection(self):
        self.video("early", [self.event()])
        self.predict("early", {0: [], 1: [], 3: []})
        result = self.evaluate()["methods"]["method"]
        self.assertEqual(result["event_metrics"]["delay_s"]["median"], .5)
        self.assertEqual(result["false_alarms"]["pre_event_false_alarm_frames"], 2)
        self.assertEqual(result["false_alarms"]["pre_event_false_alarm_episodes"], 1)

    def test_no_detections_has_explicit_denominators_and_undefined_precision(self):
        self.video("positive", [self.event()])
        self.video("negative")
        self.predict("positive")
        self.predict("negative")
        result = self.evaluate()["methods"]["method"]
        self.assertEqual(result["video_metrics"]["fn"], 1)
        self.assertEqual(result["video_metrics"]["tn"], 1)
        self.assertIsNone(result["video_metrics"]["precision"])
        self.assertEqual(result["video_metrics"]["recall"], 0.)
        self.assertEqual(result["event_metrics"]["ground_truth_events"], 1)
        self.assertEqual(result["event_metrics"]["missed_events"], 1)
        self.assertEqual(result["event_metrics"]["delay_s"]["count"], 0)
        self.assertIsNone(result["event_metrics"]["delay_s"]["median"])

    def test_reviewed_negative_is_not_missing_annotation(self):
        self.video("negative")
        self.predict("negative")
        result = self.evaluate()["methods"]["method"]
        self.assertEqual(result["video_metrics"]["tn"], 1)
        self.assertIsNone(result["video_metrics"]["recall"])
        self.assertIsNone(result["event_metrics"]["temporal_recall"])

    def test_normalized_localization_is_resolution_invariant(self):
        for video_id, width, height in (("small", 100, 80), ("large", 1920, 1080)):
            self.video(video_id, [self.event()], width=width, height=height)
            self.predict(video_id, {2: [[.2, .3, .4, .5]]})
        self.evaluate(output_dir=self.root / "report")
        rows = self.csv_rows("events.csv")
        self.assertEqual(rows[0]["center_error_norm"], rows[1]["center_error_norm"])
        self.assertAlmostEqual(float(rows[0]["center_error_norm"]), math.hypot(.1, .2))

    def test_multiple_simultaneous_events_match_nearest_boxes_one_to_one(self):
        first, second = [.05, .05, .25, .25], [.7, .6, .9, .8]
        self.video("overlap", [self.event("a", 0, 2, first), self.event("b", 0, 2, second)])
        self.predict("overlap", {1: [second, first]})
        result = self.evaluate(output_dir=self.root / "report")["methods"]["method"]
        self.assertEqual(result["event_metrics"]["detected_events"], 2)
        for row in self.csv_rows("events.csv"):
            self.assertAlmostEqual(float(row["center_error_norm"]), 0.)
            self.assertEqual(float(row["detected_start_s"]), .5)

    def test_one_box_does_not_match_two_events_at_same_frame(self):
        self.video("overlap", [self.event("a", 0, 2), self.event("b", 0, 2)])
        self.predict("overlap", {1: [[.1, .1, .3, .3]]})
        result = self.evaluate()["methods"]["method"]["event_metrics"]
        self.assertEqual((result["detected_events"], result["missed_events"]), (1, 1))

    def test_classifier_alert_localization_unavailable_and_one_event_per_frame(self):
        self.video("classifier", [self.event("a", 0, 2), self.event("b", 0, 2)])
        self.predict("classifier", {0: [], 1: []})
        result = self.evaluate()["methods"]["method"]["event_metrics"]
        self.assertEqual(result["detected_events"], 2)
        self.assertEqual(result["delay_s"]["min"], 0.)
        self.assertEqual(result["delay_s"]["max"], .5)
        self.assertEqual(result["center_error_norm"]["count"], 0)
        self.assertEqual(result["center_error_norm"]["detected_without_boxes"], 2)
        self.assertIsNone(result["center_error_norm"]["mean"])

    def test_event_frame_zero_and_inclusive_end_are_valid(self):
        self.video("zero", [self.event(start=0., end=0.)])
        self.video("end", [self.event(start=1., end=2.)])
        self.predict("zero", {0: []})
        self.predict("end", {4: []})
        result = self.evaluate()["methods"]["method"]["event_metrics"]
        self.assertEqual(result["detected_events"], 2)
        self.assertEqual(result["delay_s"], dict(count=2, min=0., median=.5, max=1.))

    def test_wrong_location_is_not_hidden_by_a_spatial_matching_threshold(self):
        self.video("wrong", [self.event(box=(0, 0, .1, .1))])
        self.predict("wrong", {2: [[.9, .9, 1, 1]]})
        result = self.evaluate()["methods"]["method"]["event_metrics"]
        self.assertEqual(result["detected_events"], 1)
        self.assertGreater(result["center_error_norm"]["mean"], 1.)

    def test_interpolated_boxes_control_matching_and_first_alert_localization(self):
        left, right = [.1, .1, .3, .3], [.7, .5, .9, .7]
        first, second = self.event("a", 0, 2, left), self.event("b", 0, 2, right)
        first["bbox_keyframes"] = [{"time_s": 0, "bbox_xyxy_norm": left},
                                   {"time_s": 2, "bbox_xyxy_norm": right}]
        second["bbox_keyframes"] = [{"time_s": 0, "bbox_xyxy_norm": right},
                                    {"time_s": 2, "bbox_xyxy_norm": left}]
        self.video("moving", [first, second])
        # At 1.5 s the centers have passed each other; static boxes would
        # reverse the assignment and report nonzero localization error.
        at_first, at_second = [.55, .4, .75, .6], [.25, .2, .45, .4]
        self.predict("moving", {3: [at_second, at_first], 4: [left, right]})
        result = self.evaluate(output_dir=self.root / "report")["methods"]["method"]
        self.assertEqual(result["event_metrics"]["detected_events"], 2)
        self.assertAlmostEqual(result["event_metrics"]["center_error_norm"]["mean"], 0.)
        rows = {row["event_id"]: row for row in self.csv_rows("events.csv")}
        self.assertEqual(json.loads(rows["a"]["pred_bbox_xyxy_norm"]), at_first)
        for actual, expected in zip(json.loads(rows["a"]["gt_bbox_xyxy_norm"]), at_first):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(rows["a"]["detected_start_s"], "1.5")

    def test_unknown_onset_still_detects_and_localizes_without_invented_delay(self):
        unknown = dict(self.event(start=0, end=3), onset_known=False)
        self.video("ongoing", [unknown])
        self.video("known", [self.event()])
        self.predict("ongoing", {2: [[.1, .1, .3, .3]]})
        self.predict("known", {3: []})
        summary = self.evaluate(output_dir=self.root / "report")
        result = summary["methods"]["method"]
        metrics = result["event_metrics"]
        self.assertEqual(result["video_metrics"]["tp"], 2)
        self.assertEqual(metrics["detected_events"], 2)
        self.assertEqual(metrics["unknown_onset_events"], 1)
        self.assertEqual(metrics["detected_unknown_onset_events"], 1)
        self.assertEqual(metrics["known_onset_events"], 1)
        self.assertEqual(metrics["delay_s"], dict(count=1, min=.5, median=.5, max=.5))
        rows = {row["video_id"]: row for row in self.csv_rows("events.csv")}
        self.assertEqual(rows["ongoing"]["delay_s"], "")
        self.assertEqual(rows["ongoing"]["onset_known"], "False")
        self.assertAlmostEqual(float(rows["ongoing"]["center_error_norm"]), 0.)
        self.assertIn("Unknown-onset events=1", (self.root / "report" / "report.txt").read_text())

    def test_ai_annotation_provenance_is_preserved_in_summary_and_text(self):
        item = self.video("ai", [self.event()])
        annotation = self.root / item["event_annotation"]
        document = json.loads(annotation.read_text())
        document.update(reviewer_type="assistant", human_reviewed=False)
        annotation.write_text(json.dumps(document))
        self.predict("ai", {2: []})
        summary = self.evaluate(output_dir=self.root / "report")
        metadata = summary["reviewed_annotations"]["ai"]
        self.assertEqual(metadata["reviewer_type"], "assistant")
        self.assertIs(metadata["human_reviewed"], False)
        self.assertEqual(summary["annotation_review_provenance"]["reviewer_type_counts"], {"assistant": 1})
        self.assertEqual(summary["annotation_review_provenance"]["human_reviewed_true"], 0)
        saved = json.loads((self.root / "report" / "summary.json").read_text())
        self.assertIs(saved["reviewed_annotations"]["ai"]["human_reviewed"], False)
        self.assertIn("reviewer_type=assistant; human_reviewed=false",
                      (self.root / "report" / "report.txt").read_text())

    def test_invalid_optional_event_fields_block_evaluation_even_when_partial(self):
        item = self.video("invalid", [self.event()])
        self.predict("invalid")
        annotation = self.root / item["event_annotation"]
        good = json.loads(annotation.read_text())
        key = {"time_s": 1., "bbox_xyxy_norm": [.1, .1, .3, .3]}
        for changes in ({"bbox_keyframes": [key, key]},
                        {"bbox_keyframes": [dict(key, time_s=5)]},
                        {"bbox_keyframes": [dict(key, bbox_xyxy_norm=[0, 0, 2, 2])]},
                        {"onset_known": "false"}, {"start_uncertainty_s": [2., 3.]},
                        {"bbox_reference_time_s": float("nan")}):
            with self.subTest(changes=changes):
                document = copy.deepcopy(good)
                document["events"][0].update(changes)
                annotation.write_text(json.dumps(document))
                with self.assertRaises(EvaluationError):
                    self.evaluate(partial=True)

    def test_missing_and_unreviewed_annotations_block_final_aggregate(self):
        self.video("reviewed")
        missing = self.video("missing")
        self.video("unreviewed", reviewed=False)
        for item in self.manifest["videos"]:
            self.predict(item["id"])
        (self.root / missing["event_annotation"]).unlink()
        output = self.root / "report"
        with self.assertRaisesRegex(EvaluationError, "Complete all-video evaluation refused"):
            self.evaluate(output_dir=output)
        self.assertFalse(output.exists())
        summary = self.evaluate(output_dir=output, partial=True)
        self.assertEqual(summary["status"], "incomplete")
        self.assertFalse(summary["all_videos_evaluated"])
        self.assertEqual(summary["methods"]["method"]["evaluated_video_ids"], ["reviewed"])
        self.assertEqual(summary["methods"]["method"]["video_metrics"]["tn"], 1)
        self.assertIn("INCOMPLETE", (output / "report.txt").read_text())

    def test_missing_predictions_and_missing_frame_zero_block_aggregate(self):
        self.video("missing")
        self.video("nozero")
        rows = self.predict("nozero")
        self.write_rows("nozero", rows[1:])
        with self.assertRaisesRegex(EvaluationError, "incomplete source-frame coverage"):
            self.evaluate()
        summary = self.evaluate(partial=True)
        result = summary["methods"]["method"]
        self.assertEqual(summary["status"], "incomplete")
        self.assertEqual(result["evaluated_videos"], 0)
        self.assertEqual(len(result["excluded_videos"]), 2)
        self.assertIsNone(result["video_metrics"]["precision"])

    def test_partial_excludes_whole_video_rather_than_incomplete_frames(self):
        self.video("positive", [self.event()])
        rows = self.predict("positive", {2: []})
        self.write_rows("positive", rows[:-1])
        result = self.evaluate(partial=True)["methods"]["method"]
        self.assertEqual(result["evaluated_videos"], 0)
        self.assertEqual(result["video_metrics"]["tp"], 0)
        self.assertEqual(result["event_metrics"]["ground_truth_events"], 0)

    def test_invalid_prediction_rows_fail_even_in_partial_mode(self):
        self.video("clip")
        good = self.predict("clip")
        cases = []
        duplicate = copy.deepcopy(good)
        duplicate.insert(1, duplicate[0])
        cases.append(duplicate)
        unsorted = copy.deepcopy(good)
        unsorted[0], unsorted[1] = unsorted[1], unsorted[0]
        cases.append(unsorted)
        for field, value in (("time_s", .1), ("time_s", float("nan")), ("incident", 1),
                             ("frame", 8), ("frame", True), ("video_id", "unknown"),
                             ("boxes_xyxy_norm", [[0, 0, 1, 1]])):
            rows = copy.deepcopy(good)
            rows[0][field] = value
            cases.append(rows)
        for box in ([0, 0, float("inf"), 1], [-.01, 0, .1, .1], [0, 0, 0, 1], [0, 0, 100, 80]):
            rows = copy.deepcopy(good)
            rows[0].update(incident=True, boxes_xyxy_norm=[box])
            cases.append(rows)
        for index, rows in enumerate(cases):
            with self.subTest(case=index):
                self.write_rows("clip", rows)
                with self.assertRaises(EvaluationError):
                    self.evaluate(partial=True)

    def test_invalid_annotation_is_never_treated_as_a_negative(self):
        item = self.video("clip", [self.event()])
        self.predict("clip")
        annotation = self.root / item["event_annotation"]
        good = json.loads(annotation.read_text())
        for changed in ({"video": "other.mp4"}, {"frame_size": [50, 40]},
                        {"reviewed": "true"}, {"events": [self.event(start=3., end=2.)]},
                        {"events": [self.event(box=(0, 0, 100, 80))]}):
            with self.subTest(changed=changed):
                annotation.write_text(json.dumps(dict(good, **changed)))
                with self.assertRaises(EvaluationError):
                    self.evaluate(partial=True)

    def test_single_jsonl_supports_multiple_videos_and_independent_methods(self):
        self.video("positive", [self.event()])
        self.video("negative")
        positive = self.predict("positive", {2: []})
        negative = self.predict("negative")
        path = self.root / "all.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in positive + negative))
        summary = evaluate(self.manifest_path, {"first": path, "second": self.predictions})
        self.assertEqual(summary["methods"]["first"]["video_metrics"], summary["methods"]["second"]["video_metrics"])
        self.assertEqual(summary["methods"]["first"]["event_metrics"], summary["methods"]["second"]["event_metrics"])

    def test_existing_nonempty_output_is_preserved(self):
        self.video("clip")
        self.predict("clip")
        output = self.root / "report"
        output.mkdir()
        protected = output / "keep.txt"
        protected.write_text("existing user output")
        with self.assertRaisesRegex(EvaluationError, "refusing to overwrite"):
            self.evaluate(output_dir=output)
        self.assertEqual(protected.read_text(), "existing user output")
        self.assertEqual(list(output.iterdir()), [protected])

    def test_cli_refuses_unreviewed_data_without_writing_metrics(self):
        self.video("clip", reviewed=False)
        self.predict("clip")
        script = Path(__file__).resolve().parents[1] / "evaluate_accidents.py"
        result = subprocess.run([sys.executable, str(script), "--manifest", str(self.manifest_path),
                                 "--predictions", f"method={self.predictions}", "--output-dir", str(self.root / "report")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("not manually reviewed", result.stderr)
        self.assertFalse((self.root / "report").exists())


if __name__ == "__main__":
    unittest.main()
