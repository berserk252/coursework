import copy
import csv
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_scene_classifier as prep
import train_scene_classifier as train

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_AV = importlib.util.find_spec("av") is not None


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class MissingPtsTrainingStateTests(unittest.TestCase):
    def test_legacy_policy_migration_requires_explicit_flag_and_same_other_fields(self):
        import torch
        train.configure_runtime(1)
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        old_contract = {"manifest_sha256": "same", "batch_size": 32}
        contract = {**old_contract, "sampling_policy": "masked_missing_causal_targets_v2"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            train.save_checkpoint(path, model, optimizer, scaler, {"optimizer_steps": 21, "next_batch": 21}, old_contract)
            with self.assertRaises(ValueError):
                train.load_checkpoint(path, model, optimizer, scaler, contract, torch.device("cpu"))
            restored = train.load_checkpoint(path, model, optimizer, scaler, contract, torch.device("cpu"), True)
            self.assertEqual((restored["optimizer_steps"], restored["next_batch"]), (21, 21))
            self.assertEqual(restored["input_policy_migrations"][0]["to"], contract["sampling_policy"])
            with self.assertRaises(ValueError):
                train.load_checkpoint(path, model, optimizer, scaler, {**contract, "batch_size": 16}, torch.device("cpu"), True)

    def test_all_valid_path_preserves_logits_gradients_batchnorm_and_rng(self):
        import torch
        train.configure_runtime(1)
        torch.manual_seed(31)
        images = torch.randn(2, 4, 3, 2, 2)
        original = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 5), torch.nn.BatchNorm1d(5),
                                       torch.nn.Dropout(.2), torch.nn.Linear(5, 1))
        updated = copy.deepcopy(original)
        rng = torch.get_rng_state()
        expected = original(images.reshape(8, 3, 2, 2)).reshape(2, 4).mean(dim=1)
        expected.sum().backward()
        after = torch.get_rng_state()
        torch.set_rng_state(rng)
        actual = train.window_logits(updated, images)
        actual.sum().backward()
        self.assertTrue(torch.equal(expected, actual))
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        for name, value in original.state_dict().items():
            self.assertTrue(torch.equal(value, updated.state_dict()[name]), name)
        for a, b in zip(original.parameters(), updated.parameters()):
            self.assertTrue(torch.equal(a.grad, b.grad))

    def test_masked_optimizer_checkpoint_resume_matches_uninterrupted(self):
        import torch
        train.configure_runtime(1)
        train.seed_everything(53)

        def make_model():
            return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 5),
                                       torch.nn.Dropout(.2), torch.nn.Linear(5, 1))

        def step(model, optimizer):
            images = torch.randn(2, 4, 3, 2, 2)
            images[0, 0] = float("nan")
            optimizer.zero_grad(set_to_none=True)
            loss = train.window_logits(model, images).square().mean()
            loss.backward()
            optimizer.step()

        model = make_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        contract = {"sampling_policy": "masked_missing_causal_targets_v2"}
        step(model, optimizer)
        step(model, optimizer)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            train.save_checkpoint(path, model, optimizer, scaler, {"optimizer_steps": 2, "next_batch": 2}, contract)
            step(model, optimizer)
            expected = copy.deepcopy(model.state_dict())
            resumed = make_model()
            resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=.01)
            progress = train.load_checkpoint(path, resumed, resumed_optimizer, scaler, contract, torch.device("cpu"))
            self.assertEqual(progress["next_batch"], 2)
            step(resumed, resumed_optimizer)
            for name, value in expected.items():
                self.assertTrue(torch.equal(value, resumed.state_dict()[name]), name)


def manifest_fixture():
    windows = []
    for group, split in (("a", "train"), ("b", "val")):
        for i, window in enumerate(prep.make_windows(10, 30)):
            windows.append({**window, "window_id": f"{group}:{i}", "relative_path": f"{group}.mp4",
                            "group_id": group, "canonical_source": group, "original_id_inferred": group,
                            "camera_group": "camera_" + group, "onset_s": 10, "duration_s": 30, "video_size_bytes": 5, "split": split})
    return {"schema_version": 1, "training_ready": True, "label_policy": prep.LABEL_POLICY,
            "protocol": "custom_44_video_holdout", "review_provenance": {"human_reviewed": False},
            "reserved_evaluation_originals": ["held_out"], "reserved_evaluation_camera_groups": ["held_out_camera"],
            "window_policy": {"window_length_s": 1, "negative_safety_gap_s": 1,
                              "positive_start_after_onset_s": 0.5, "positive_end_after_onset_s": 3}, "windows": windows}


class SceneManifestTests(unittest.TestCase):
    def test_windows_are_bounded_and_gap_is_excluded(self):
        for onset in (0, 0.2, 1, 1.99, 2, 5, 29.7):
            for row in prep.make_windows(onset, 30):
                self.assertGreaterEqual(row["start_s"], 0)
                if row["label"] == 0:
                    self.assertLessEqual(row["end_s"], onset - 1 + 1e-6)
                else:
                    self.assertGreaterEqual(row["start_s"], onset + 0.5 - 1e-6)
                    self.assertLessEqual(row["end_s"], min(onset + 3, 30) + 1e-6)
        with self.assertRaises(ValueError):
            prep.make_windows(5, 30, safety_gap=0)

    def test_source_camera_holdout_and_window_leaks_are_rejected(self):
        manifest = manifest_fixture()
        self.assertEqual(prep.validate_manifest(manifest)["groups"], 2)
        for field, value in (("canonical_source", "a"), ("camera_group", "camera_a"), ("canonical_source", "held_out"), ("camera_group", "held_out_camera"), ("canonical_source", "youtube:unresolved_alias:video193_00")):
            broken = copy.deepcopy(manifest)
            broken["windows"][-1][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                prep.validate_manifest(broken)
        for label, start, end in ((0, 8.1, 9.1), (1, 12.1, 13.1)):
            broken = copy.deepcopy(manifest)
            broken["windows"][0].update(label=label, start_s=start, end_s=end)
            with self.assertRaises(ValueError):
                prep.validate_manifest(broken)
        blocked = copy.deepcopy(manifest)
        blocked["training_ready"] = False
        with self.assertRaises(ValueError):
            prep.validate_manifest(blocked)

    def test_split_is_deterministic_for_whole_components(self):
        names = ["a", "b", "c", "d", "e"]
        self.assertEqual(prep.split_groups(names, 0.2, 42), prep.split_groups(names[::-1], 0.2, 42))
        self.assertEqual(list(prep.split_groups(names, 0.2, 42).values()).count("val"), 1)

    def test_preparation_expands_exclusion_to_entire_camera_component(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows, official, reviews = [], [], {}
            for name, source, camera in (("a", "a", "shared"), ("b", "b", "shared"), ("c", "c", "cam_c"), ("c2", "c", "cam_c2"), ("d", "d", "cam_d")):
                filename = name + ".mp4"
                (root / filename).write_bytes(b"video")
                rows.append({"filename": filename, "original_id_inferred": source, "official_path": "real_videos/" + filename,
                             "official_accident_time_s": 10, prep.PROTOCOLS["custom_44_video_holdout"]: True})
                official.append({"path": "real_videos/" + filename, "accident_time": 10, "duration": 30,
                                 "split_in_distribution": "train", "split_geo_aware": "train", "type": "single"})
                reviews[filename] = {"canonical_source": source, "camera_group": camera, "exclude": name == "a",
                                     "exclusion_reason": "visual_holdout_duplicate" if name == "a" else "",
                                     "timing_verified": True, "pre_onset_normal_policy_applied": True, "incident_window_policy_applied": True}
            for filename, data in (("candidates.csv", rows), ("metadata.csv", official)):
                with (root / filename).open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                    writer.writeheader()
                    writer.writerows(data)
            leakage = {"reserved_evaluation_youtube_ids": ["held_out"], "evaluation_candidates_without_local_original_file": [{"evaluation_id": "video147", "youtube_id": None}]}
            (root / "leakage.json").write_text(json.dumps(leakage))
            review = {"provenance": {"review_method": "automated_fingerprint_and_official_onset_policy", "human_reviewed": False,
                                     "label_policy": prep.LABEL_POLICY, "evaluation_originals_reserved": True,
                                     "camera_grouping_method": "conservative_visual_components", "evaluation_aliases_protected": ["video147"]}, "files": reviews}
            (root / "review.json").write_text(json.dumps(review))
            args = SimpleNamespace(candidates=root / "candidates.csv", metadata=root / "metadata.csv", leakage_map=root / "leakage.json",
                                   review=root / "review.json", dataset_root=root, protocol="custom_44_video_holdout", window_length=1,
                                   safety_gap=1, windows_per_class=2, validation_fraction=0.2, seed=42)
            with patch.object(prep, "probe_video", return_value={"duration_s": 30, "fps": 10}):
                result = prep.prepare(args)
            self.assertEqual({row["relative_path"] for row in result["windows"]}, {"c.mp4", "c2.mp4", "d.mp4"})
            self.assertEqual(len({row["split"] for row in result["windows"] if row["canonical_source"] == "c"}), 1)
            self.assertEqual(result["excluded_video_counts"]["excluded_source_camera_component"], 2)
            self.assertFalse(result["review_provenance"]["human_reviewed"])


@unittest.skipUnless(HAS_AV and shutil.which("ffmpeg"), "PyAV and ffmpeg required")
class CausalDecoderTests(unittest.TestCase):
    def test_real_vfr_gap_is_missing_not_a_future_or_outside_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "gap.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                            "testsrc=size=32x32:rate=30:duration=4", "-vf",
                            "select='eq(n,0)+eq(n,61)+eq(n,83)+eq(n,90)+eq(n,99)+eq(n,101)'",
                            "-fps_mode", "vfr", "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", str(video)], check=True)
            with self.assertRaises(RuntimeError):
                train.read_causal_frames(video, 2.367, 3.367, 4)
            pictures, actual = train.read_causal_frames(video, 2.367, 3.367, 4, allow_missing=True)
            self.assertIsNone(pictures[0])
            self.assertIsNone(actual[0])
            self.assertEqual([round(t, 3) for t in actual[1:]], [2.767, 3.0, 3.367])
            for i, pts in enumerate(actual):
                if pts is not None:
                    self.assertGreaterEqual(pts, 2.367)
                    self.assertLessEqual(pts, 2.367 + (i + 1) / 4 - 1e-5)

    def test_vfr_uses_actual_pts_and_never_future_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "vfr.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=32x32:rate=10:duration=2",
                            "-vf", "select='eq(n,0)+eq(n,1)+eq(n,3)+eq(n,7)+eq(n,8)+eq(n,12)+eq(n,19)'",
                            "-fps_mode", "vfr", "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", str(video)], check=True)
            pictures, actual = train.read_causal_frames(video, 0.25, 1.8, 4)
            self.assertEqual(len(pictures), 4)
            self.assertEqual([round(x, 3) for x in actual], [0.3, 0.8, 1.2, 1.2])
            for i, pts in enumerate(actual):
                self.assertGreaterEqual(pts, 0.25)
                self.assertLessEqual(pts, 0.25 + (i + 1) * 1.55 / 4 - 1e-5)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_missing_targets_never_enter_cnn_or_its_mean(self):
        import torch
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(1, 1, bias=False))
        with torch.no_grad():
            model[1].weight.fill_(2)
        seen = []
        model.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
        images = torch.tensor([1., float("nan"), 3., 2., 4., float("nan")]).reshape(2, 3, 1, 1, 1)
        logits = train.window_logits(model, images)
        self.assertTrue(torch.equal(logits, torch.tensor([4., 6.])))
        self.assertEqual(seen[0].shape[0], 4)
        self.assertTrue(torch.isfinite(seen[0]).all())
        logits.sum().backward()
        self.assertTrue(torch.equal(model[1].weight.grad, torch.tensor([[5.]])))
        with self.assertRaisesRegex(RuntimeError, "entirely unobserved"):
            train.window_logits(model, torch.full((1, 4, 1, 1, 1), float("nan")))

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_one_cpu_optimizer_step_decodes_a_synthetic_video(self):
        import torch
        train.configure_runtime(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "synthetic.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=5:duration=2",
                            "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", str(video)], check=True)
            dataset = train.WindowDataset([{"window_id": "synthetic:0", "relative_path": video.name,
                                            "start_s": 0.25, "end_s": 1.5, "label": 1}], root, 2, 64)
            images, label, _ = dataset[0]
            model = train.build_model("none").train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            before = model.classifier[1].weight.detach().clone()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(train.window_logits(model, images.unsqueeze(0)), label.unsqueeze(0))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            self.assertTrue(bool(torch.isfinite(loss)))
            self.assertFalse(torch.equal(before, model.classifier[1].weight))


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TrainingStateTests(unittest.TestCase):
    def setUp(self):
        train.configure_runtime(1)

    def test_checkpoint_resume_restores_optimizer_rng_and_batch_cursor(self):
        import torch
        train.seed_everything(42)
        model = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(0.2), torch.nn.Linear(5, 1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        inputs, target = torch.ones(2, 3), torch.ones(2, 1)

        def step(net, opt):
            opt.zero_grad()
            loss = ((net(inputs) - target) ** 2).mean()
            loss.backward()
            opt.step()

        step(model, optimizer)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            progress = {"epoch": 2, "next_batch": 1, "optimizer_steps": 5}
            contract = {"manifest": "frozen", "batch_size": 2}
            train.save_checkpoint(path, model, optimizer, scaler, progress, contract)
            step(model, optimizer)
            expected = {name: value.detach().clone() for name, value in model.state_dict().items()}
            resumed = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(0.2), torch.nn.Linear(5, 1))
            resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.01)
            actual = train.load_checkpoint(path, resumed, resumed_optimizer, scaler, contract, torch.device("cpu"))
            self.assertEqual(actual, progress)
            step(resumed, resumed_optimizer)
            for name, value in resumed.state_dict().items():
                self.assertTrue(torch.equal(value, expected[name]), name)
            with self.assertRaises(ValueError):
                train.load_checkpoint(path, resumed, resumed_optimizer, scaler, {"manifest": "changed"}, torch.device("cpu"))
        full = train.epoch_indices(9, 42, 2, 0, 2)
        self.assertEqual(train.epoch_indices(9, 42, 2, 1, 2), full[2:])

    def test_training_loop_resumes_without_repeating_or_skipping_updates(self):
        import torch

        class SyntheticDataset:
            def __init__(self, windows, root, frames, size, training=False, seed=0, epoch=0):
                self.windows, self.frames, self.size, self.epoch = windows, frames, size, epoch

            def __len__(self):
                return len(self.windows)

            def __getitem__(self, index):
                return torch.full((self.frames, 3, self.size, self.size), (index + 1) / 10), torch.tensor(float(self.windows[index]["label"])), index

        def tiny_model(*args):
            return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Dropout(0.2), torch.nn.Linear(3 * 8 * 8, 1))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for filename in ("a.mp4", "b.mp4"):
                (root / filename).write_bytes(b"video")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(manifest_fixture()))
            common = ["--manifest", str(manifest), "--dataset-root", str(root), "--device", "cpu", "--weights", "none",
                      "--workers", "0", "--threads", "1", "--amp", "none", "--batch-size", "1", "--frames-per-window", "2", "--image-size", "8"]
            with patch.object(train, "build_model", side_effect=tiny_model), patch.object(train, "WindowDataset", SyntheticDataset):
                self.assertEqual(train.main(common + ["--output", str(root / "resume"), "--max-steps", "1"]), 0)
                self.assertEqual(train.main(common + ["--output", str(root / "resume"), "--max-steps", "3"]), 0)
                self.assertEqual(train.main(common + ["--output", str(root / "reference"), "--max-steps", "3"]), 0)
            resumed = torch.load(root / "resume/last.pt", map_location="cpu", weights_only=False)
            reference = torch.load(root / "reference/last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(resumed["progress"]["next_batch"], 3)
            self.assertEqual(resumed["progress"]["optimizer_steps"], 3)
            self.assertEqual(resumed["progress"], reference["progress"])
            for name, value in resumed["model"].items():
                self.assertTrue(torch.equal(value, reference["model"][name]), name)

    def test_session_deadline_saves_a_resumable_checkpoint(self):
        import torch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for filename in ("a.mp4", "b.mp4"):
                (root / filename).write_bytes(b"video")
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest_fixture()))
            args = ["--manifest", str(path), "--dataset-root", str(root), "--output", str(root / "run"),
                    "--device", "cpu", "--weights", "none", "--workers", "0", "--threads", "1", "--amp", "none"]
            with patch.object(train, "build_model", return_value=torch.nn.Linear(3, 1)), patch.object(train.time, "monotonic", side_effect=[0, 28801, 28801]):
                self.assertEqual(train.main(args), 0)
            status = json.loads((root / "run/status.json").read_text())
            self.assertEqual(status["status"], "checkpointed_session_stop")
            state = torch.load(root / "run/last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(state["progress"]["optimizer_steps"], 0)
            with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as error:
                train.main(args + ["--session-seconds", "28801"])
            self.assertEqual(error.exception.code, 2)

    def test_efficientnet_cpu_forward_without_download(self):
        import torch
        model = train.build_model("none").eval()
        with torch.inference_mode():
            logits = train.window_logits(model, torch.zeros(1, 2, 3, 64, 64))
        self.assertEqual(tuple(logits.shape), (1,))
        self.assertTrue(bool(torch.isfinite(logits).all()))


if __name__ == "__main__":
    unittest.main()
