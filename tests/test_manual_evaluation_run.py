import copy
import fcntl
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_manual_evaluation as batch


class ManualBatchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        for filename in ("source.mp4", "road.json", "custom.pt", "seg.pt", "event.json"):
            (self.root / filename).write_text("{}")
        self.item = {"id": "sample", "filename": "source.mp4", "width": 16, "height": 16, "fps": 5., "frames": 3,
                     "duration_s": .6, "source": str(self.root / "source.mp4"), "sha256": batch.sha(self.root / "source.mp4"),
                     "road_annotation": str(self.root / "road.json"), "road_annotation_sha256": batch.sha(self.root / "road.json"),
                     "optical_flow": {"road_seconds": 10., "bg_delay_s": 2.5, "incident_s": 4.}, "flow_sensitivity": "sensitive",
                     "yolo_options": {"hz": 4., "imgsz": 1280}, "snapshot_times_s": [.06, .3, .54]}
        self.config = {"schema_version": 1, "event_labels_are_detector_inputs": False,
                       "models": {"custom": str(self.root / "custom.pt"), "seg": str(self.root / "seg.pt")}, "videos": [self.item]}
        self.runtime = self.root / "runtime.json"; batch.save(self.runtime, self.config)
        evaluation_item = {key: self.item[key] for key in ("id", "filename", "width", "height", "fps", "frames", "duration_s")}
        evaluation_item["event_annotation"] = "event.json"
        self.evaluation = self.root / "evaluation.json"
        batch.save(self.evaluation, {"schema_version": 1, "videos": [evaluation_item]})
        self.out = self.root / "out"

    def tearDown(self):
        self.temporary.cleanup()

    def frozen_fixture(self, fake_core=False, methods=None, optical_options=None, threads=2):
        here = Path(batch.__file__).parent
        code = self.root / "source_code"; code.mkdir()
        for filename in ("run_manual_evaluation.py", "evaluate_accidents.py", "accident_annotations.py"):
            shutil.copy2(here / filename, code / filename)
        if fake_core:
            (code / "flow_polygons.py").write_text('''import argparse,json
from pathlib import Path
import cv2,numpy as np
p=argparse.ArgumentParser();p.add_argument('--out_dir');p.add_argument('--predictions_jsonl');p.add_argument('--video_id');a,_=p.parse_known_args()
out=Path(a.out_dir)/'combined';out.mkdir(parents=True,exist_ok=True)
w=cv2.VideoWriter(str(out/'source.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),5,(16,16))
with open(a.predictions_jsonl,'w') as f:
 for i in range(3):
  w.write(np.full((16,16,3),i*30,np.uint8));f.write(json.dumps(dict(video_id=a.video_id,frame=i,time_s=i/5,incident=False,boxes_xyxy_norm=[]))+'\\n')
w.release()
''')
        self.out.mkdir()
        return batch.prepare(self.runtime, self.evaluation, self.out, code_dir=code, methods=methods,
                             optical_options=optical_options, threads_per_worker=threads)

    def make_legacy_freeze(self):
        path = self.out / "_run/freeze.json"
        frozen = batch.read(path)
        frozen.pop("methods")
        contract = {key: value for key, value in frozen.items() if key not in {"created_utc", "run_fingerprint"}}
        frozen["run_fingerprint"] = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
        batch.save(path, frozen)
        return frozen

    def write_predictions(self, path, frames=(0, 1, 2)):
        path.write_text("".join(json.dumps({"video_id": "sample", "frame": frame, "time_s": frame/5,
                                         "incident": False, "boxes_xyxy_norm": []}) + "\n" for frame in frames))

    def test_whitelist_rejects_gt_and_nonuniform_snapshots(self):
        batch.validate_config(self.config)
        for modify in (lambda x: x.update(events=[]), lambda x: x["videos"][0].update(label_hint="normal"),
                       lambda x: x["videos"][0]["optical_flow"].update(event_time=1),
                       lambda x: x.update(analysis_policy={"exclusions_enabled": True}),
                       lambda x: x["videos"][0].update(snapshot_times_s=[.1, .2, .3])):
            broken = copy.deepcopy(self.config); modify(broken)
            with self.assertRaises(ValueError):
                batch.validate_config(broken)

    def test_commands_manual_roads_frame_zero_and_cpu_environment(self):
        for method in batch.METHODS:
            command = batch.detector_command(self.item, method, self.config, self.out, self.root)
            for flag, value in (("--road_mode", "manual"), ("--include_frame_zero", "1"), ("--outputs", "combined"),
                                ("--velocity_source", "farneback" if method == "optical_flow" else "yolo_tracks")):
                self.assertEqual(command[command.index(flag) + 1], value)
            self.assertNotIn(str(self.evaluation), command)
            self.assertNotIn("event.json", " ".join(command))
            if method == "yolo_vectors":
                self.assertEqual(command[command.index("--yolo_field_mode") + 1], "local_affine")
            else:
                self.assertNotIn("--yolo_field_mode", command)
        self.assertEqual(batch.CPU_ENV["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(batch.CPU_ENV["OPENCV_FFMPEG_THREADS"], "1")

    def test_freeze_verifies_sources_roads_models_and_code(self):
        _, frozen = self.frozen_fixture()
        batch.verify_frozen(self.out / "_run", self.runtime, self.evaluation)
        self.assertEqual(frozen["total_jobs"], 2)
        copied_evaluation = batch.read(self.out / "_run/evaluation_manifest.json")
        self.assertEqual(copied_evaluation["videos"][0]["event_annotation"], str(self.root / "event.json"))
        for filename in ("source.mp4", "road.json", "custom.pt"):
            path = self.root / filename; original = path.read_bytes(); path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                batch.verify_assets(self.config, frozen)
            path.write_bytes(original)
        code = self.out / "_run/code/run_manual_evaluation.py"; code.chmod(0o644); code.write_text("changed")
        with self.assertRaises(ValueError):
            batch.verify_frozen(self.out / "_run")

    def test_flow_modes_and_single_thread_are_frozen_and_resume_requires_match(self):
        options = dict(bg_camera_mode='refined', stop_confirmation='fresh')
        _, frozen = self.frozen_fixture(methods=['optical_flow'], optical_options=options, threads=1)
        self.assertEqual(frozen['flow_options'], options)
        environment = batch.frozen_environment(frozen)
        self.assertTrue(all(environment[key] == '1' for key in batch.THREAD_ENV_KEYS))
        self.assertEqual(environment['CUDA_VISIBLE_DEVICES'], '')
        _, resumed = batch.prepare(self.runtime, self.evaluation, self.out, methods=['optical_flow'],
                                   optical_options=options, threads_per_worker=1)
        self.assertEqual(resumed, frozen)
        with self.assertRaisesRegex(ValueError, 'optical-flow options differ'):
            batch.prepare(self.runtime, self.evaluation, self.out, methods=['optical_flow'], threads_per_worker=1)
        with self.assertRaisesRegex(ValueError, 'thread limits differ'):
            batch.prepare(self.runtime, self.evaluation, self.out, methods=['optical_flow'], optical_options=options)

    def test_optical_modes_are_forwarded_only_to_flow_without_changing_timing(self):
        options = dict(bg_camera_mode='refined', stop_confirmation='fresh')
        flow = batch.detector_command(self.item, 'optical_flow', self.config, self.out, self.root, options)
        yolo = batch.detector_command(self.item, 'yolo_vectors', self.config, self.out, self.root, options)
        for flag, value in (('--bg_camera_mode', 'refined'), ('--stop_confirmation', 'fresh')):
            self.assertEqual(flow[flow.index(flag)+1], value)
            self.assertNotIn(flag, yolo)
        for key, value in self.item['optical_flow'].items():
            self.assertEqual(flow[flow.index('--'+key)+1], str(value))
        self.assertEqual(flow[flow.index('--debug_masks')+1], '1')
        self.assertNotIn('--debug_masks', yolo)
        self.assertEqual(flow[flow.index('--snapshot_times')+1], ','.join(str(t) for t in self.item['snapshot_times_s']))
        self.assertNotIn('event.json', ' '.join(flow))
        default = batch.detector_command(self.item, 'optical_flow', self.config, self.out, self.root)
        self.assertNotIn('--bg_camera_mode', default)
        self.assertNotIn('--debug_masks', default)

    def test_invalid_processing_or_environment_contract_is_rejected(self):
        for options in ({}, {'bg_camera_mode':'refined'}, {'bg_camera_mode':'bad','stop_confirmation':'fresh'},
                        {'bg_camera_mode':'fixed','stop_confirmation':'fresh','event_time':1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                batch.flow_options(options)
        for threads in (0, 3, True, '1'):
            with self.subTest(threads=threads), self.assertRaises(ValueError):
                batch.worker_environment(threads)
        with self.assertRaisesRegex(ValueError, 'require optical_flow'):
            self.frozen_fixture(methods=['yolo_vectors'], optical_options=dict(bg_camera_mode='refined',stop_confirmation='fresh'))

    def test_frozen_option_tampering_cannot_change_a_running_contract(self):
        self.frozen_fixture()
        path = self.out/'_run/freeze.json'
        frozen = batch.read(path)
        frozen['flow_options']['stop_confirmation'] = 'fresh'
        batch.save(path, frozen)
        with self.assertRaisesRegex(ValueError, 'contract changed'):
            batch.verify_frozen(self.out/'_run')

    def test_legacy_freeze_without_flow_options_keeps_legacy_defaults(self):
        self.frozen_fixture()
        path = self.out/'_run/freeze.json'
        frozen = batch.read(path)
        frozen.pop('flow_options')
        contract = {k:v for k,v in frozen.items() if k not in ('created_utc','run_fingerprint')}
        frozen['run_fingerprint'] = hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
        batch.save(path, frozen)
        before = path.read_bytes()
        _, resumed = batch.prepare(self.runtime,self.evaluation,self.out)
        self.assertEqual(resumed,frozen)
        self.assertEqual(path.read_bytes(),before)

    def test_single_thread_worker_uses_frozen_modes_without_loading_gt(self):
        options = dict(bg_camera_mode='refined',stop_confirmation='fresh')
        self.frozen_fixture(fake_core=True,methods=['optical_flow'],optical_options=options,threads=1)
        run = self.out/'_run'
        (run/'evaluation_manifest.json').unlink()
        (self.root/'event.json').unlink()
        command = [sys.executable,str(run/'code/run_manual_evaluation.py'),'--worker','--runtime-config',str(run/'runtime_config.json'),
                   '--snapshot-dir',str(run/'code'),'--method','optical_flow','--video-id','sample','--out-dir',str(self.out)]
        result = subprocess.run(command,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        proof = batch.read(self.out/'optical_flow/jobs/sample/cpu_proof.json')
        self.assertEqual(proof['schema_version'], 2)
        self.assertEqual(proof['threads_per_worker'],1)
        self.assertEqual(proof['opencv_threads'],1)
        self.assertIsNone(proof['torch_threads'])
        self.assertFalse(proof['opencl_in_use'])
        self.assertEqual(proof['neural_modules_loaded'],[])
        marker = next(line for line in result.stdout.splitlines() if line.startswith('DETECTOR_COMMAND '))
        actual = json.loads(marker.split(' ',1)[1])
        self.assertEqual(actual[actual.index('--bg_camera_mode')+1],'refined')
        self.assertEqual(actual[actual.index('--stop_confirmation')+1],'fresh')
        self.assertEqual(actual[actual.index('--debug_masks')+1],'1')

    def test_video_verification_respects_cv_threads_and_historical_default(self):
        video = self.root/'combined.mp4'; video.write_bytes(b'synthetic')
        for environment, expected in (({'CV_THREADS':'1'}, 1), ({}, 2)):
            capture = SimpleNamespace(isOpened=lambda:True, get=lambda key:5.,
                                      read=Mock(side_effect=[(True, SimpleNamespace(size=1))]*3+[(False, None)]),
                                      release=Mock())
            cv2 = SimpleNamespace(setNumThreads=Mock(), VideoCapture=lambda path:capture, CAP_PROP_FPS=5)
            with self.subTest(environment=environment), patch.dict(sys.modules, cv2=cv2), \
                    patch.dict(batch.os.environ, environment, clear=True):
                result = batch.check_video(video, self.item)
            cv2.setNumThreads.assert_called_once_with(expected)
            capture.release.assert_called_once()
            self.assertEqual(result['decoded_frames'],3)

    def test_measured_cpu_proof_rejects_drift_and_accepts_legacy_receipts(self):
        _, frozen = self.frozen_fixture(methods=['optical_flow'], threads=1)
        job = self.out/'optical_flow/jobs/sample'; job.mkdir(parents=True)
        self.write_predictions(job/'predictions.jsonl')
        proof = dict(schema_version=2,status='complete',cpu_only=True,cuda_visible_devices='',cuda_initialized=False,
                     blocked_imports=[],neural_modules_loaded=[],threads_per_worker=1,opencv_threads=1,
                     torch_threads=None,opencl_in_use=False)
        with patch.object(batch, 'check_video', return_value={'synthetic':True}):
            for method, changes in (('optical_flow',{}), ('yolo_vectors',{'torch_threads':1})):
                batch.save(job/'cpu_proof.json', {**proof, **changes})
                batch.verify_result(job,self.item,method,frozen)
            invalid = [dict(threads_per_worker=2),dict(opencv_threads=2),dict(torch_threads=1),
                       dict(opencl_in_use=True),dict(opencv_threads=True),dict(schema_version=3)]
            for changes in invalid:
                batch.save(job/'cpu_proof.json', {**proof, **changes})
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    batch.verify_result(job,self.item,'optical_flow',frozen)
            for missing in ('opencv_threads','torch_threads','opencl_in_use'):
                incomplete = dict(proof); incomplete.pop(missing)
                batch.save(job/'cpu_proof.json',incomplete)
                with self.subTest(missing=missing), self.assertRaises(ValueError):
                    batch.verify_result(job,self.item,'optical_flow',frozen)
            legacy = {k:v for k,v in proof.items() if k not in ('schema_version','opencv_threads','torch_threads','opencl_in_use','threads_per_worker')}
            batch.save(job/'cpu_proof.json',legacy)
            batch.verify_result(job,self.item,'optical_flow',frozen)
            batch.save(job/'cpu_proof.json',{**legacy,'threads_per_worker':2})
            with self.assertRaisesRegex(ValueError,'thread limits differ'):
                batch.verify_result(job,self.item,'optical_flow',frozen)
            batch.save(job/'cpu_proof.json',{**proof,'torch_threads':2})
            with self.assertRaisesRegex(ValueError,'Torch threads differ'):
                batch.verify_result(job,self.item,'yolo_vectors',frozen)

    def test_predictions_require_frame_zero_and_complete_coverage(self):
        predictions = self.root / "predictions.jsonl"
        self.write_predictions(predictions)
        self.assertEqual(batch.validate_predictions(predictions, self.item)["frames"], 3)
        self.write_predictions(predictions, (1, 2))
        with self.assertRaises(ValueError):
            batch.validate_predictions(predictions, self.item)
        self.write_predictions(predictions, (0, 0, 1))
        with self.assertRaises(ValueError):
            batch.validate_predictions(predictions, self.item)

    def test_optical_worker_no_neural_receipt_and_changed_video_cannot_resume(self):
        _, frozen = self.frozen_fixture(fake_core=True)
        run = self.out / "_run"
        # Detector workers must work without access to either event contents
        # or the evaluation manifest; only the final parent evaluator needs it.
        (run / "evaluation_manifest.json").unlink()
        (self.root / "event.json").unlink()
        command = [sys.executable, str(run / "code/run_manual_evaluation.py"), "--worker", "--runtime-config", str(run / "runtime_config.json"),
                   "--snapshot-dir", str(run / "code"), "--method", "optical_flow", "--video-id", "sample", "--out-dir", str(self.out)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        job = self.out / "optical_flow/jobs/sample"
        proof = batch.read(job / "cpu_proof.json")
        self.assertEqual(proof["neural_modules_loaded"], [])
        self.assertEqual(proof["blocked_imports"], [])
        self.assertFalse(proof["cuda_initialized"])
        self.assertTrue(batch.job_complete(job, self.item, "optical_flow", frozen))
        receipt = batch.read(job / "receipt.json")
        self.assertEqual(receipt["verification"]["video"]["decoded_frames"], 3)
        batch.publish(self.out, self.item, "optical_flow")
        self.assertTrue((self.out / "optical_flow/predictions/sample.jsonl").is_symlink())
        video, _ = batch.result_paths(job, self.item)
        with video.open("ab") as stream: stream.write(b"tamper")
        self.assertFalse(batch.job_complete(job, self.item, "optical_flow", frozen))

    def test_second_parent_cannot_overwrite_running_status(self):
        self.out.mkdir(); batch.save(self.out / "status.json", {"status": "RUNNING", "sentinel": 123})
        with batch.parent_lock(self.out), patch("sys.stderr", new_callable=io.StringIO):
            result = batch.main(["--runtime-config", str(self.runtime), "--evaluation-manifest", str(self.evaluation), "--out-dir", str(self.out)])
        self.assertEqual(result, 2)
        self.assertEqual(batch.read(self.out / "status.json"), {"status": "RUNNING", "sentinel": 123})

    def test_orphan_worker_lock_serializes_replacement_and_reuses_receipt(self):
        self.frozen_fixture(fake_core=True)
        run = self.out / "_run"
        job = self.out / "optical_flow/jobs/sample"; job.mkdir(parents=True)
        command = [sys.executable, str(run / "code/run_manual_evaluation.py"), "--worker", "--runtime-config", str(run / "runtime_config.json"),
                   "--snapshot-dir", str(run / "code"), "--method", "optical_flow", "--video-id", "sample", "--out-dir", str(self.out)]
        with (job / "worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            time.sleep(.3)
            self.assertIsNone(process.poll())
            self.assertFalse((job / "predictions.jsonl").exists())
            fcntl.flock(lock, fcntl.LOCK_UN)
            stdout, stderr = process.communicate(timeout=15)
            self.assertEqual(process.returncode, 0, stdout + stderr)
        receipt_sha = batch.sha(job / "receipt.json")
        video, predictions = batch.result_paths(job, self.item)
        before = (video.stat().st_mtime_ns, predictions.stat().st_mtime_ns)
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(batch.sha(job / "receipt.json"), receipt_sha)
        self.assertEqual(before, (video.stat().st_mtime_ns, predictions.stat().st_mtime_ns))

    def test_failed_jobs_are_explicit_and_never_start_evaluator(self):
        self.frozen_fixture()
        args = SimpleNamespace(runtime_config=self.runtime, evaluation_manifest=self.evaluation, out_dir=self.out, flow_workers=1, yolo_workers=1)
        with patch.object(batch.subprocess, "run", return_value=SimpleNamespace(returncode=1)) as run:
            self.assertEqual(batch.run_parent(args), 1)
        self.assertEqual(run.call_count, 2)
        self.assertTrue(all("--worker" in call.args[0] for call in run.call_args_list))
        state = batch.read(self.out / "status.json")
        self.assertEqual(state["status"], "FAILED")
        self.assertEqual(state["counts"], {"FAILED": 2})
        self.assertFalse(state["evaluation_started"])
        self.assertFalse((self.out / "evaluation").exists())

    def test_method_selection_is_nonempty_unique_and_canonical(self):
        self.assertEqual(batch.normalize_methods(), batch.METHODS)
        self.assertEqual(batch.normalize_methods(["yolo_vectors", "optical_flow"]), batch.METHODS)
        self.assertEqual(batch.normalize_methods(["yolo_vectors"]), ("yolo_vectors",))
        for invalid in ([], ["unknown"], ["yolo_vectors", "yolo_vectors"], "yolo_vectors", [None]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                batch.normalize_methods(invalid)

    def test_selected_methods_are_frozen_fingerprinted_and_required_for_resume(self):
        _, selected = self.frozen_fixture(methods=["yolo_vectors"])
        self.assertEqual(selected["methods"], ["yolo_vectors"])
        self.assertEqual(selected["total_jobs"], 1)
        _, resumed = batch.prepare(self.runtime, self.evaluation, self.out, methods=["yolo_vectors"])
        self.assertEqual(selected, resumed)
        with self.assertRaisesRegex(ValueError, "method selection differs"):
            batch.prepare(self.runtime, self.evaluation, self.out)
        other = self.root / "both"; other.mkdir()
        _, both = batch.prepare(self.runtime, self.evaluation, other, code_dir=self.root / "source_code")
        self.assertEqual(both["methods"], list(batch.METHODS))
        self.assertEqual(both["total_jobs"], 2)
        self.assertNotEqual(selected["run_fingerprint"], both["run_fingerprint"])
        _, reordered = batch.prepare(self.runtime, self.evaluation, other, methods=["yolo_vectors", "optical_flow"])
        self.assertEqual(both, reordered)

    def test_legacy_freeze_without_selection_means_both_and_is_not_rewritten(self):
        self.frozen_fixture()
        legacy = self.make_legacy_freeze()
        path = self.out / "_run/freeze.json"; before = path.read_bytes()
        _, resumed = batch.prepare(self.runtime, self.evaluation, self.out)
        self.assertEqual(resumed, legacy)
        self.assertEqual(batch.frozen_methods(resumed), batch.METHODS)
        self.assertEqual(path.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "method selection differs"):
            batch.prepare(self.runtime, self.evaluation, self.out, methods=["yolo_vectors"])
        self.assertEqual(path.read_bytes(), before)

    def test_wrong_selection_refuses_resume_without_overwriting_existing_status(self):
        self.frozen_fixture(methods=["yolo_vectors"])
        original = {"status": "DONE", "sentinel": "preserve this completed run"}
        batch.save(self.out / "status.json", original)
        with patch("sys.stderr", new_callable=io.StringIO) as error:
            result = batch.main(["--runtime-config", str(self.runtime), "--evaluation-manifest", str(self.evaluation),
                                 "--out-dir", str(self.out)])
        self.assertEqual(result, 1)
        self.assertIn("method selection differs", error.getvalue())
        self.assertEqual(batch.read(self.out / "status.json"), original)

    def test_worker_rejects_method_outside_frozen_selection_without_loading_gt(self):
        self.frozen_fixture(methods=["yolo_vectors"])
        run = self.out / "_run"
        (run / "evaluation_manifest.json").unlink()
        (self.root / "event.json").unlink()
        args = SimpleNamespace(snapshot_dir=run / "code", runtime_config=run / "runtime_config.json",
                               method="optical_flow", video_id="sample", out_dir=self.out)
        with self.assertRaisesRegex(ValueError, "not selected"):
            batch.worker(args)
        self.assertFalse((self.out / "optical_flow").exists())

    def test_selected_worker_limits_ignore_unselected_counts(self):
        self.frozen_fixture(methods=["yolo_vectors"])
        args = SimpleNamespace(runtime_config=self.runtime, evaluation_manifest=self.evaluation, out_dir=self.out,
                               methods=["yolo_vectors"], flow_workers=100, yolo_workers=16)
        with patch.object(batch.ThreadPoolExecutor, "__init__", autospec=True, side_effect=RuntimeError("pool reached")) as pool:
            with self.assertRaisesRegex(RuntimeError, "pool reached"):
                batch.run_parent(args)
        self.assertEqual(pool.call_args.args[1], 16)
        state = batch.read(self.out / "status.json")
        self.assertEqual(state["flow_workers"], 0)
        self.assertEqual(state["yolo_workers"], 16)
        self.assertEqual(state["methods"], ["yolo_vectors"])
        self.assertEqual(set(state["jobs"]), {"yolo_vectors/sample"})

    def test_nonpositive_selected_workers_and_selected_cpu_overcommit_fail_early(self):
        for methods, flow, yolo in ((["yolo_vectors"], 0, 0), (["yolo_vectors"], 0, 17),
                                    (["optical_flow"], 0, 2), (["optical_flow"], 17, 0),
                                    (list(batch.METHODS), 8, 9)):
            args = SimpleNamespace(runtime_config=self.runtime, evaluation_manifest=self.evaluation, out_dir=self.out,
                                   methods=methods, flow_workers=flow, yolo_workers=yolo)
            with self.subTest(methods=methods, flow=flow, yolo=yolo), self.assertRaises(ValueError):
                batch.run_parent(args)
        self.assertFalse(self.out.exists())

    def test_selected_parent_starts_one_pool_worker_and_evaluator_then_resumes(self):
        self.frozen_fixture(methods=["yolo_vectors"])
        executed = set()

        def fake_run(command, **kwargs):
            if "--worker" in command:
                executed.add(command[command.index("--method") + 1])
            else:
                attempt = Path(command[command.index("--output-dir") + 1]); attempt.mkdir(parents=True)
                batch.save(attempt / "summary.json", {"synthetic_evaluator": True})
            return SimpleNamespace(returncode=0)

        argv = ["--runtime-config", str(self.runtime), "--evaluation-manifest", str(self.evaluation),
                "--out-dir", str(self.out), "--methods", "yolo_vectors", "--flow-workers", "0", "--yolo-workers", "16"]
        real_pool = batch.ThreadPoolExecutor
        with patch.object(batch, "job_complete", side_effect=lambda job, item, method, frozen: method in executed), \
                patch.object(batch, "publish"), patch.object(batch.subprocess, "run", side_effect=fake_run) as run, \
                patch.object(batch, "ThreadPoolExecutor", wraps=real_pool) as pools:
            self.assertEqual(batch.main(argv), 0)
        self.assertEqual([call.args[0] for call in pools.call_args_list], [16])
        self.assertEqual(executed, {"yolo_vectors"})
        self.assertEqual(run.call_count, 2)
        evaluator = next(call.args[0] for call in run.call_args_list if "--worker" not in call.args[0])
        predictions = [evaluator[index + 1] for index, value in enumerate(evaluator) if value == "--predictions"]
        self.assertEqual(predictions, [f"yolo_vectors={self.out/'yolo_vectors/predictions'}"])
        state = batch.read(self.out / "status.json")
        self.assertEqual(state["status"], "DONE")
        self.assertEqual(state["total_jobs"], 1)
        self.assertEqual(state["counts"], {"DONE": 1})
        self.assertEqual(state["methods"], ["yolo_vectors"])
        self.assertEqual(batch.read(self.out / "_run/evaluation_receipt.json")["methods"], ["yolo_vectors"])
        receipt_sha = batch.sha(self.out / "_run/evaluation_receipt.json")
        with patch.object(batch, "job_complete", return_value=True), patch.object(batch, "publish"), \
                patch.object(batch.subprocess, "run") as resumed:
            self.assertEqual(batch.main(argv), 0)
        resumed.assert_not_called()
        self.assertEqual(batch.sha(self.out / "_run/evaluation_receipt.json"), receipt_sha)

    def test_legacy_evaluation_receipt_without_methods_resumes_as_both(self):
        self.frozen_fixture()
        frozen = self.make_legacy_freeze()
        evaluation_output = self.root / "previous_evaluation"; evaluation_output.mkdir()
        batch.save(self.out / "_run/evaluation_receipt.json", {"run_fingerprint": frozen["run_fingerprint"],
                    "output_dir": str(evaluation_output), "outputs_sha256": {}})
        args = SimpleNamespace(runtime_config=self.runtime, evaluation_manifest=self.evaluation, out_dir=self.out,
                               flow_workers=1, yolo_workers=1)
        with patch.object(batch, "job_complete", return_value=True), patch.object(batch, "publish"), \
                patch.object(batch.subprocess, "run") as run:
            self.assertEqual(batch.run_parent(args), 0)
        run.assert_not_called()
        self.assertEqual(batch.read(self.out / "status.json")["methods"], list(batch.METHODS))


if __name__ == "__main__":
    unittest.main()
