"""Checks for leakage protection and honest weak-label timing semantics."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from build_classifier_review import (camera_match, canonical_candidate_source, describe, hamming,
                                      pair_groups, source_id, timing_policy)


class ReviewTests(unittest.TestCase):
    def test_known_source_id_does_not_guess_unknown_alias(self):
        self.assertEqual(source_id("abcDE_12345_01.mp4"), "youtube:abcDE_12345")
        self.assertEqual(source_id("video147.mp4"), "unresolved_alias:video147")
        self.assertEqual(canonical_candidate_source("unresolved_alias:video193_00"),
                         "unresolved_alias:video193_00")
        self.assertEqual(canonical_candidate_source("abcDE_12345"), "youtube:abcDE_12345")

    def test_connected_components_reserve_transitive_camera_members(self):
        rng = np.random.default_rng(122)
        scenes = [rng.integers(0, 256, (72, 128), dtype=np.uint8) for _ in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            records = []
            # Evaluation camera matches only the second clip from known source A.
            # The first clip must nevertheless be in the reserved component.
            for index, (scene, source, kind) in enumerate([
                    (scenes[0], "youtube:A", "candidate"),
                    (scenes[1], "youtube:A", "candidate"),
                    (scenes[1], "unresolved_alias:video147", "evaluation"),
                    (scenes[2], "youtube:B", "candidate")]):
                samples, features = describe(np.stack([scene] * 3))
                tiny = Path(directory) / f"{index}.npz"
                np.savez_compressed(tiny, samples=samples)
                features.update(status="complete", tiny_samples=str(tiny))
                records.append(dict(key=str(index), filename=f"{index}.mp4", kind=kind,
                    canonical_source=source, evaluation_id="video147" if kind == "evaluation" else None,
                    fingerprint=features))
            components, joins, pairs, aliases = pair_groups(records)
            self.assertEqual(components.root(0), components.root(2))
            self.assertNotEqual(components.root(0), components.root(3))
            self.assertEqual(pairs, 6)
            self.assertEqual(len(aliases), 3)
            self.assertIn("three_sample_exact_pixels", {join["method"] for join in joins})

    def test_nominal_frame_count_never_controls_onset(self):
        row = {"official_accident_time_s": "10.5", "official_duration_s": "30",
               "official_accident_frame": "999999", "official_no_frames": "1"}
        verified, reasons, evidence = timing_policy(row, {"status": "complete", "duration_s": 30.04})
        self.assertTrue(verified)
        self.assertFalse(reasons)
        self.assertFalse(evidence["onset_frame_column_used"])
        self.assertFalse(evidence["nominal_fps_used_for_timing"])
        row["official_accident_time_s"] = "30.1"
        self.assertFalse(timing_policy(row, {"status": "complete", "duration_s": 30.04})[0])

    def test_duration_disagreement_excludes_timing(self):
        row = {"official_accident_time_s": "10", "official_duration_s": "20"}
        valid, reasons, _ = timing_policy(row, {"status": "complete", "duration_s": 25.})
        self.assertFalse(valid)
        self.assertIn("official_vs_actual_duration_difference_exceeds_0.2s", reasons)
        row["official_accident_time_s"] = "nan"
        valid, _, evidence = timing_policy(row, {"status": "complete", "duration_s": 25.})
        self.assertFalse(valid)
        self.assertEqual(evidence, {})  # rejected metadata remains strict-JSON serializable

    def test_blank_frames_cannot_be_camera_join_evidence(self):
        _, features = describe(np.zeros((3, 72, 128), np.uint8))
        self.assertFalse(features["descriptor_usable"])
        self.assertTrue(np.isfinite(features["layout"]).all())

    def test_evaluation_guard_is_broader_but_explicitly_bounded(self):
        score = dict(phash_distance=20, dhash_distance=20,
                     layout_cosine=.90, edge_cosine=.82)
        self.assertFalse(camera_match(score))
        self.assertTrue(camera_match(score, guard=True))
        score["layout_cosine"] = .5
        self.assertFalse(camera_match(score, guard=True))
        self.assertEqual(hamming("0000000000000000", "000000000000000f"), 4)


if __name__ == "__main__":
    unittest.main()
