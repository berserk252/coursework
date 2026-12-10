"""Resume a CPU-only, frozen-code comparison on manually marked road regions.

Runtime configuration has a strict whitelist and contains no event labels.
Only the final evaluator receives the separate event-annotation manifest.
Each detector runs in a fresh process, with isolated output files and a receipt
that verifies complete frame-zero-inclusive predictions and decoded video.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.abc
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import threading
import time

METHODS = ("optical_flow", "yolo_vectors")
NEURAL = {"torch", "torchvision", "ultralytics", "vehicle_tracker", "yolo_velocity_source"}
FLOW_KEYS = {"road_seconds", "bg_delay_s", "incident_s"}
VIDEO_KEYS = {"id", "filename", "width", "height", "fps", "frames", "duration_s", "sha256", "source",
              "road_annotation", "road_annotation_sha256", "optical_flow", "flow_sensitivity", "yolo_options", "snapshot_times_s"}
TOP_KEYS = {"schema_version", "created_for", "event_labels_are_detector_inputs", "analysis_policy", "models", "videos", "model_sha256"}
CPU_ENV = {"CUDA_VISIBLE_DEVICES": "", "CV_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
           "OPENBLAS_NUM_THREADS": "2", "OPENCV_FFMPEG_THREADS": "1", "OPENCV_FFMPEG_CAPTURE_OPTIONS": "threads;1",
           "OPENCV_FFMPEG_WRITER_OPTIONS": "threads;1", "YOLO_AUTOINSTALL": "false", "YOLO_OFFLINE": "true",
           "YOLO_VERBOSE": "false", "PYTHONUNBUFFERED": "1"}
THREAD_ENV_KEYS = ("CV_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
FLOW_DEFAULTS = {"bg_camera_mode": "fixed", "stop_confirmation": "legacy"}


def flow_options(options=None):
    result = dict(FLOW_DEFAULTS if options is None else options)
    if set(result) != set(FLOW_DEFAULTS):
        raise ValueError("Unknown or incomplete optical-flow processing options")
    if result["bg_camera_mode"] not in ("fixed", "registered", "refined", "reference") or result["stop_confirmation"] not in ("legacy", "fresh"):
        raise ValueError("Invalid optical-flow background/confirmation mode")
    return result


def worker_environment(threads=2):
    if type(threads) is not int or threads not in (1, 2):
        raise ValueError("CPU threads per worker must be 1 or 2")
    return {**CPU_ENV, **{name: str(threads) for name in THREAD_ENV_KEYS}}


def frozen_environment(frozen):
    environment = frozen["worker_environment"]
    if not isinstance(environment, dict) or environment.get("CV_THREADS") not in ("1", "2"):
        raise ValueError("Invalid frozen CPU worker environment")
    if environment != worker_environment(int(environment["CV_THREADS"])):
        raise ValueError("Frozen CPU worker environment must keep GPU disabled and thread limits consistent")
    return dict(environment)


class RunLocked(ValueError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def safe_name(value):
    return isinstance(value, str) and bool(value) and value not in {".", ".."} and Path(value).name == value and "\\" not in value and not any(ord(c) < 32 for c in value)


def number(value, minimum=0, positive=False):
    return type(value) in (int, float) and math.isfinite(value) and (value > minimum if positive else value >= minimum)


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def normalize_methods(methods=None):
    """Return the nonempty method selection in stable fingerprint/job order."""
    if methods is None:
        return METHODS
    if (not isinstance(methods, (list, tuple)) or not methods
            or any(not isinstance(method, str) or method not in METHODS for method in methods)
            or len(set(methods)) != len(methods)):
        raise ValueError("Choose each selected method once: optical_flow, yolo_vectors")
    return tuple(method for method in METHODS if method in methods)


def frozen_methods(frozen):
    # Historical runs without an explicit selection always contained both
    # branches. Never reinterpret such a run as a new single-method run.
    if "methods" not in frozen:
        return METHODS
    if frozen["methods"] is None:
        raise ValueError("Frozen method selection is invalid")
    return normalize_methods(frozen["methods"])


def validate_config(config):
    if not isinstance(config, dict) or set(config) - TOP_KEYS or type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("Runtime configuration has unknown keys or schema; event/label fields are forbidden")
    if config.get("event_labels_are_detector_inputs") is not False:
        raise ValueError("Runtime must explicitly declare event_labels_are_detector_inputs:false")
    if config.get("analysis_policy", {}).get("exclusions_enabled") is True:
        raise ValueError("This complete-video comparison does not enable analysis exclusions")
    models = config.get("models")
    if not isinstance(models, dict) or set(models) != {"custom", "seg"} or any(not isinstance(p, str) or not Path(p).is_absolute() for p in models.values()):
        raise ValueError("Runtime models must name absolute local custom and seg weight paths")
    if "model_sha256" in config and (set(config["model_sha256"]) != set(models) or not all(valid_sha(v) for v in config["model_sha256"].values())):
        raise ValueError("Invalid expected model SHA256 map")
    videos = config.get("videos")
    if not isinstance(videos, list) or not videos:
        raise ValueError("Runtime needs a nonempty video list")
    ids, filenames = set(), set()
    for item in videos:
        if not isinstance(item, dict) or set(item) != VIDEO_KEYS:
            raise ValueError("Runtime video keys must exactly match the safe whitelist; event/label inputs are forbidden")
        if not safe_name(item["id"]) or not safe_name(item["filename"]) or Path(item["filename"]).suffix.lower() != ".mp4" or item["id"] in ids or item["filename"] in filenames:
            raise ValueError("Unsafe/duplicate video ID or filename")
        ids.add(item["id"]); filenames.add(item["filename"])
        if any(type(item[k]) is not int or item[k] < 1 for k in ("width", "height", "frames")) or not number(item["fps"], positive=True) or not number(item["duration_s"], positive=True):
            raise ValueError("Invalid source dimensions/timebase")
        if abs(item["duration_s"] - item["frames"] / item["fps"]) > 1 / item["fps"] + 1e-6:
            raise ValueError("Runtime duration disagrees with source frame coverage")
        for path_key, sha_key in (("source", "sha256"), ("road_annotation", "road_annotation_sha256")):
            if not isinstance(item[path_key], str) or not Path(item[path_key]).is_absolute() or not valid_sha(item[sha_key]):
                raise ValueError("Absolute source/road paths and SHA256 values are required")
        if not isinstance(item["optical_flow"], dict) or set(item["optical_flow"]) != FLOW_KEYS or not all(number(v, positive=True) for v in item["optical_flow"].values()):
            raise ValueError("Invalid per-video optical-flow parameter whitelist")
        if item["flow_sensitivity"] not in {"standard", "sensitive", "relaxed"}:
            raise ValueError("Unsupported hole sensitivity")
        options = item["yolo_options"]
        if not isinstance(options, dict) or set(options) != {"hz", "imgsz"} or not number(options["hz"], positive=True) or type(options["imgsz"]) is not int or options["imgsz"] < 32:
            raise ValueError("Invalid YOLO parameter whitelist")
        snapshots = item["snapshot_times_s"]
        if not isinstance(snapshots, list) or len(snapshots) != 3 or any(not number(t) or abs(t - item["duration_s"] * fraction) > 0.0011 for t, fraction in zip(snapshots, (0.1, 0.5, 0.9))):
            raise ValueError("Snapshots must be uniform 10/50/90 percent duration, independently of event labels")
    # Omit narrative policy/other metadata from the detector-facing snapshot.
    return {"schema_version": 1, "event_labels_are_detector_inputs": False, "models": models,
            "videos": videos, **({"model_sha256": config["model_sha256"]} if "model_sha256" in config else {})}


def verify_assets(config, frozen=None, item=None):
    assets = {}
    for video in ([item] if item is not None else config["videos"]):
        for key, expected in (("source", video["sha256"]), ("road_annotation", video["road_annotation_sha256"])):
            path = video[key]
            if sha(path) != expected:
                raise ValueError(f"SHA256 mismatch: {path}")
            assets[path] = expected
    for kind, path in config["models"].items():
        digest = sha(path)
        expected = config.get("model_sha256", {}).get(kind)
        if expected is not None and digest != expected:
            raise ValueError(f"Model SHA256 differs from runtime: {kind}")
        if frozen is not None and digest != frozen["model_sha256"][kind]:
            raise ValueError(f"Frozen model changed: {kind}")
        assets[path] = digest
    return assets


def verify_frozen(run_dir, config_path=None, evaluation_manifest=None, check_evaluation=True):
    frozen = read(run_dir / "freeze.json")
    contract = {key: value for key, value in frozen.items() if key not in ("created_utc", "run_fingerprint")}
    if hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest() != frozen["run_fingerprint"]:
        raise ValueError("Frozen run contract changed")
    frozen_environment(frozen)
    flow_options(frozen.get("flow_options"))
    methods = frozen_methods(frozen)
    if frozen["total_jobs"] != frozen["total_videos"] * len(methods):
        raise ValueError("Frozen method selection and job count disagree")
    if config_path is not None and sha(config_path) != frozen["original_runtime_sha256"]:
        raise ValueError("Runtime configuration changed; use a new output directory")
    if evaluation_manifest is not None and sha(evaluation_manifest) != frozen["original_evaluation_manifest_sha256"]:
        raise ValueError("Evaluation manifest changed; use a new output directory")
    for name, digest in frozen["code_sha256"].items():
        if sha(run_dir / "code" / name) != digest:
            raise ValueError("Frozen code changed: " + name)
    if sha(run_dir / "runtime_config.json") != frozen["runtime_sha256"]:
        raise ValueError("Frozen runtime configuration changed")
    if check_evaluation and sha(run_dir / "evaluation_manifest.json") != frozen["evaluation_manifest_sha256"]:
        raise ValueError("Frozen evaluation manifest changed")
    return frozen


def prepare(config_path, evaluation_manifest, out, code_dir=None, methods=None, *, optical_options=None, threads_per_worker=2):
    methods = normalize_methods(methods)
    options = flow_options(optical_options)
    environment = worker_environment(threads_per_worker)
    if "optical_flow" not in methods and options != FLOW_DEFAULTS:
        raise ValueError("Optical-flow processing options require optical_flow in selected methods")
    config = validate_config(read(config_path))
    run_dir = out / "_run"
    if run_dir.exists():
        frozen = verify_frozen(run_dir, config_path, evaluation_manifest)
        if frozen_methods(frozen) != methods:
            raise ValueError("Frozen method selection differs; use a new output directory")
        if flow_options(frozen.get("flow_options")) != options:
            raise ValueError("Frozen optical-flow options differ; use a new output directory")
        if frozen_environment(frozen) != environment:
            raise ValueError("Frozen worker thread limits differ; use a new output directory")
        verify_assets(config, frozen)
        return config, frozen
    if (out / "status.json").exists():
        raise ValueError("Output has status without a frozen run; use a new output directory")
    assets = verify_assets(config)
    from evaluate_accidents import load_manifest
    evaluation_videos = load_manifest(evaluation_manifest)
    runtime_by_id = {v["id"]: v for v in config["videos"]}
    if set(runtime_by_id) != {v.id for v in evaluation_videos}:
        raise ValueError("Evaluation/runtime video IDs differ")
    annotation_sha256 = {}
    for video in evaluation_videos:
        item = runtime_by_id[video.id]
        if any(getattr(video, key) != item[key] for key in ("filename", "width", "height", "fps", "frames", "duration_s")):
            raise ValueError("Evaluation/runtime source metadata differ: " + video.id)
        if video.annotation_path is None:
            raise ValueError("Final evaluation annotation path is missing: " + video.id)
        annotation_sha256[str(video.annotation_path)] = sha(video.annotation_path)
    stage = out / "_run.preparing"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "code").mkdir(parents=True)
    here = Path(code_dir) if code_dir else Path(__file__).resolve().parent
    for path in sorted(here.glob("*.py")):
        shutil.copy2(path, stage / "code" / path.name)
    save(stage / "runtime_config.json", config)
    # Preserve relative annotation references when moving the manifest into
    # the frozen directory; workers never receive this separate manifest.
    evaluation_document = read(evaluation_manifest)
    for item in evaluation_document["videos"]:
        item["event_annotation"] = str(next(v.annotation_path for v in evaluation_videos if v.id == item["id"]))
    save(stage / "evaluation_manifest.json", evaluation_document)
    frozen = {"schema_version": 1, "created_utc": now(), "original_runtime_sha256": sha(config_path),
              "runtime_sha256": sha(stage / "runtime_config.json"), "original_evaluation_manifest_sha256": sha(evaluation_manifest),
              "evaluation_manifest_sha256": sha(stage / "evaluation_manifest.json"),
              "evaluation_annotation_sha256": annotation_sha256,
              "code_sha256": {p.name: sha(p) for p in sorted((stage / "code").glob("*.py"))},
              "asset_sha256": assets, "model_sha256": {k: assets[p] for k, p in config["models"].items()},
              "methods": list(methods), "total_videos": len(config["videos"]), "total_jobs": len(config["videos"]) * len(methods),
              "cpu_only": True, "worker_environment": environment, "flow_options": options, "event_labels_are_detector_inputs": False,
              "manual_road_annotations": True, "include_frame_zero": True}
    contract = {k: v for k, v in frozen.items() if k != "created_utc"}
    frozen["run_fingerprint"] = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    save(stage / "freeze.json", frozen)
    for path in (stage / "code").glob("*.py"):
        path.chmod(0o444)
    stage.rename(run_dir)
    return config, frozen


def detector_command(item, method, config, job_dir, code_dir, optical_options=None):
    if method not in METHODS:
        raise ValueError("Unknown method: " + method)
    args = [str(code_dir / "flow_polygons.py"), "--video", item["source"], "--out_dir", str(job_dir),
            "--road_mode", "manual", "--road_annotation", item["road_annotation"], "--video_id", item["id"],
            "--predictions_jsonl", str(job_dir / "predictions.jsonl"), "--include_frame_zero", "1", "--outputs", "combined",
            "--profile", "short_accidents", "--max_width", "640", "--cell", "24", "--memory", ".9",
            "--egomotion", "1", "--edges", "1", "--bg", "1", "--bg_diff_frac", ".25",
            "--repeat_handling", "fresh", "--gate_diagnostics", "1", "--hole_sensitivity", item["flow_sensitivity"],
            "--snapshot_times", ",".join(str(t) for t in item["snapshot_times_s"]),
            "--velocity_source", "farneback" if method == "optical_flow" else "yolo_tracks"]
    for key in sorted(FLOW_KEYS):
        args += ["--" + key, str(item["optical_flow"][key])]
    options = flow_options(optical_options)
    if method == "optical_flow" and options != FLOW_DEFAULTS:
        for key, value in options.items():
            args += ["--" + key, value]
        args += ["--debug_masks", "1"]
    if method == "yolo_vectors":
        args += ["--yolo_field_mode", "local_affine",
                 "--yolo_model", config["models"]["custom"], "--yolo_seg_model", config["models"]["seg"],
                 "--yolo_hz", str(item["yolo_options"]["hz"]), "--yolo_imgsz", str(item["yolo_options"]["imgsz"]),
                 "--yolo_tracks_csv", str(job_dir / "yolo_tracks.csv")]
    return args


def validate_predictions(path, item):
    from evaluate_accidents import Video, load_predictions
    video = Video(item["id"], item["filename"], item["width"], item["height"], item["fps"], item["frames"], item["duration_s"], None)
    result = load_predictions(path, [video])
    if result.issues:
        raise ValueError("Incomplete/invalid prediction JSONL: " + json.dumps(result.issues))
    return {"frames": result.counts[video.id], "sha256": sha(path), "annotation_path": None}


def check_video(path, item):
    import cv2
    cv2.setNumThreads(int(os.environ.get("CV_THREADS", "2")))
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("Missing/unreadable combined output: " + str(path))
    count, fps = 0, float(capture.get(cv2.CAP_PROP_FPS))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame is None or not frame.size:
                raise ValueError("Empty output frame")
            count += 1
    finally:
        capture.release()
    if count != item["frames"] or abs(fps - item["fps"]) > 0.001:
        raise ValueError(f"Incomplete decoded combined video: {count}/{item['frames']}, fps={fps}")
    return {"decoded_frames": count, "fps": fps, "sha256": sha(path), "bytes": Path(path).stat().st_size, "include_frame_zero": True}


def result_paths(job_dir, item):
    return job_dir / "combined" / (Path(item["filename"]).stem + ".mp4"), job_dir / "predictions.jsonl"


def verify_result(job_dir, item, method, frozen, previous=None):
    video_path, predictions_path = result_paths(job_dir, item)
    prediction = validate_predictions(predictions_path, item)
    proof = read(job_dir / "cpu_proof.json")
    if proof.get("cpu_only") is not True or proof.get("cuda_visible_devices") != "" or proof.get("cuda_initialized") is not False or proof.get("status") != "complete":
        raise ValueError("CPU-only worker proof is missing/invalid")
    if method == "optical_flow" and (proof.get("blocked_imports") or proof.get("neural_modules_loaded")):
        raise ValueError("Neural module loaded/attempted in optical-flow worker")
    proof_version = proof.get("schema_version", 1)
    if type(proof_version) is not int or proof_version not in (1, 2):
        raise ValueError("Unsupported CPU worker proof schema")
    threads = int(frozen_environment(frozen)["CV_THREADS"])
    # Historical receipts lack actual pool measurements. Check every resource
    # field they do contain; version2 requires the complete measured proof.
    for name in ("threads_per_worker", "opencv_threads"):
        if proof_version == 2 or name in proof:
            if type(proof.get(name)) is not int or proof[name] != threads:
                raise ValueError("CPU worker proof thread limits differ from frozen environment: " + name)
    if proof_version == 2 or "torch_threads" in proof:
        expected_torch_threads = threads if method == "yolo_vectors" else None
        actual_torch_threads = proof.get("torch_threads")
        if actual_torch_threads != expected_torch_threads or (
                expected_torch_threads is not None and type(actual_torch_threads) is not int):
            raise ValueError("CPU worker proof Torch threads differ from frozen environment")
        if proof_version == 2 and "torch_threads" not in proof:
            raise ValueError("CPU worker proof Torch thread measurement is missing")
    if (proof_version == 2 or "opencl_in_use" in proof) and proof.get("opencl_in_use") is not False:
        raise ValueError("CPU worker proof must keep OpenCL disabled")
    if previous is None:
        video = check_video(video_path, item)
    else:
        video = previous["verification"]["video"]
        if video.get("decoded_frames") != item["frames"] or video.get("include_frame_zero") is not True or sha(video_path) != video["sha256"]:
            raise ValueError("Previously verified combined video changed or lacks frame zero")
        if prediction["sha256"] != previous["verification"]["predictions"]["sha256"]:
            raise ValueError("Previously verified predictions changed")
    return {"predictions": prediction, "video": video, "cpu_only": True,
            "run_fingerprint": frozen["run_fingerprint"], "method": method, "video_id": item["id"]}


def job_complete(job_dir, item, method, frozen):
    receipt_path = job_dir / "receipt.json"
    if not receipt_path.is_file():
        return False
    try:
        receipt = read(receipt_path)
        if receipt.get("status") != "DONE" or receipt.get("run_fingerprint") != frozen["run_fingerprint"] or receipt.get("method") != method or receipt.get("video_id") != item["id"]:
            return False
        verify_result(job_dir, item, method, frozen, receipt)
        return True
    except (OSError, KeyError, ValueError):
        return False


def symlink_atomic(target, link):
    link.parent.mkdir(parents=True, exist_ok=True)
    temporary = link.with_name(link.name + ".tmp")
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(os.path.relpath(target, link.parent))
    temporary.replace(link)


def publish(out, item, method):
    job_dir = out / method / "jobs" / item["id"]
    video, predictions = result_paths(job_dir, item)
    symlink_atomic(video, out / method / "combined" / (item["id"] + ".mp4"))
    symlink_atomic(predictions, out / method / "predictions" / (item["id"] + ".jsonl"))


class NoNeural(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.blocked = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in NEURAL:
            self.blocked.append(fullname)
            raise ImportError("Neural modules forbidden in optical-flow worker: " + fullname)


def worker(args):
    run_dir = args.snapshot_dir.parent
    frozen = verify_frozen(run_dir, check_evaluation=False)
    os.environ.update(frozen_environment(frozen))
    if args.method not in frozen_methods(frozen):
        raise ValueError("Worker method is not selected in the frozen run: " + args.method)
    if sha(args.runtime_config) != frozen["runtime_sha256"]:
        raise ValueError("Worker runtime differs from frozen configuration")
    config = validate_config(read(args.runtime_config))
    item = next(v for v in config["videos"] if v["id"] == args.video_id)
    job_dir = args.out_dir / args.method / "jobs" / item["id"]
    job_dir.mkdir(parents=True, exist_ok=True)
    # A worker can outlive a crashed/detached parent. A replacement waits here
    # and rechecks its receipt instead of writing the same video concurrently.
    with (job_dir / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            verify_assets(config, frozen, item)
            if job_complete(job_dir, item, args.method, frozen):
                return 0
            (job_dir / "receipt.json").unlink(missing_ok=True)
            return _worker_locked(args, config, item, frozen, job_dir)
        except Exception as exc:
            save(job_dir / "status.json", {"status": "FAILED", "error": str(exc), "failed_utc": now(), "cpu_only": True})
            raise


def _worker_locked(args, config, item, frozen, job_dir):
    threads = int(frozen_environment(frozen)["CV_THREADS"])
    yolo_config = job_dir / "yolo_config"
    (yolo_config / "Ultralytics").mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(yolo_config)
    os.environ["MPLCONFIGDIR"] = str(job_dir / "matplotlib_config")
    sys.path.insert(0, str(args.snapshot_dir))
    guard, torch, cv2 = None, None, None
    proof = {"schema_version": 2, "status": "failed", "cpu_only": True, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
             "cuda_initialized": False, "blocked_imports": [], "neural_modules_loaded": [], "threads_per_worker": threads}
    save(job_dir / "status.json", {"status": "RUNNING", "started_utc": now(), "pid": os.getpid(), "cpu_only": True})
    try:
        if args.method == "optical_flow":
            guard = NoNeural()
            if any(name.split(".")[0] in NEURAL for name in sys.modules):
                raise RuntimeError("Worker loaded neural modules before optical-flow guard")
            sys.meta_path.insert(0, guard)
        else:
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(threads)
            original_predict = YOLO.predict

            def predict_cpu(model, *positional, **options):
                if options.get("device") not in (None, "cpu"):
                    raise RuntimeError("YOLO attempted a non-CPU device")
                options["device"] = "cpu"
                return original_predict(model, *positional, **options)

            YOLO.predict = predict_cpu
        import cv2
        cv2.setNumThreads(threads)
        cv2.ocl.setUseOpenCL(False)
        sys.argv = detector_command(item, args.method, config, job_dir, args.snapshot_dir,
                                    optical_options=frozen.get("flow_options"))
        print("DETECTOR_COMMAND", json.dumps(sys.argv), flush=True)
        try:
            runpy.run_path(sys.argv[0], run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
        proof["status"] = "complete"
    finally:
        proof["blocked_imports"] = guard.blocked if guard else []
        proof["neural_modules_loaded"] = sorted(name for name in sys.modules if name.split(".")[0] in NEURAL)
        proof["cuda_initialized"] = bool(torch.cuda.is_initialized()) if torch is not None else False
        proof["opencv_threads"] = cv2.getNumThreads() if cv2 is not None else None
        proof["torch_threads"] = torch.get_num_threads() if torch is not None else None
        proof["opencl_in_use"] = bool(cv2.ocl.useOpenCL()) if cv2 is not None else None
        save(job_dir / "cpu_proof.json", proof)
    verification = verify_result(job_dir, item, args.method, frozen)
    receipt = {"status": "DONE", "completed_utc": now(), "run_fingerprint": frozen["run_fingerprint"],
               "method": args.method, "video_id": item["id"], "cpu_only": True, "verification": verification}
    save(job_dir / "receipt.json", receipt)
    save(job_dir / "status.json", receipt)
    return 0


@contextmanager
def parent_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RunLocked("Another batch parent holds run.lock") from exc
        yield


def run_parent(args):
    threads = getattr(args, "threads_per_worker", 2)
    environment = worker_environment(threads)
    options = flow_options(dict(bg_camera_mode=getattr(args, "flow_bg_camera_mode", "fixed"),
                                stop_confirmation=getattr(args, "flow_stop_confirmation", "legacy")))
    os.environ.update(environment)
    methods = normalize_methods(getattr(args, "methods", None))
    requested_workers = {"optical_flow": args.flow_workers, "yolo_vectors": args.yolo_workers}
    workers = {method: requested_workers[method] for method in methods}
    if any(type(count) is not int or count < 1 for count in workers.values()) or threads * sum(workers.values()) > 32:
        raise ValueError("Selected methods need positive workers using at most 32 CPU total")
    with parent_lock(args.out_dir):
        args._parent_lock_acquired = True
        config, frozen = prepare(args.runtime_config, args.evaluation_manifest, args.out_dir, methods=methods,
                                 optical_options=options, threads_per_worker=threads)
        run_dir, state_lock = args.out_dir / "_run", threading.Lock()
        states = {f"{method}/{v['id']}": {"status": "PENDING"} for method in methods for v in config["videos"]}
        state = {"status": "RUNNING", "started_utc": now(), "cpu_only": True, "run_fingerprint": frozen["run_fingerprint"],
                 "methods": list(methods), "total_jobs": len(states),
                 "flow_workers": workers.get("optical_flow", 0), "yolo_workers": workers.get("yolo_vectors", 0),
                 "threads_per_worker": threads, "flow_options": options, "jobs": states}

        def update(key, status, **extra):
            with state_lock:
                states[key] = {"status": status, **extra}
                state["counts"] = dict(Counter(v["status"] for v in states.values()))
                state["updated_utc"] = now()
                save(args.out_dir / "status.json", state)

        def execute(item, method):
            key = f"{method}/{item['id']}"
            job_dir = args.out_dir / method / "jobs" / item["id"]
            if job_complete(job_dir, item, method, frozen):
                publish(args.out_dir, item, method)
                update(key, "DONE", resumed=True)
                return True
            job_dir.mkdir(parents=True, exist_ok=True)
            for target in (args.out_dir / method / "combined" / (item["id"] + ".mp4"), args.out_dir / method / "predictions" / (item["id"] + ".jsonl")):
                target.unlink(missing_ok=True)
            update(key, "RUNNING", started_utc=now())
            command = [sys.executable, "-u", str(run_dir / "code" / Path(__file__).name), "--worker", "--runtime-config", str(run_dir / "runtime_config.json"),
                       "--out-dir", str(args.out_dir), "--snapshot-dir", str(run_dir / "code"), "--method", method, "--video-id", item["id"]]
            try:
                with (job_dir / "worker.log").open("a") as log:
                    log.write(f"\nWORKER_START {now()}\n"); log.flush()
                    result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **environment})
                if result.returncode != 0 or not job_complete(job_dir, item, method, frozen):
                    raise RuntimeError(f"Worker failed/receipt invalid: exit={result.returncode}; see {job_dir/'worker.log'}")
                publish(args.out_dir, item, method)
                update(key, "DONE", resumed=False, completed_utc=now())
                return True
            except Exception as exc:
                failure = {"status": "FAILED", "error": str(exc), "failed_utc": now(), "cpu_only": True}
                save(job_dir / "status.json", failure)
                update(key, "FAILED", error=str(exc))
                return False

        args._parent_state_started = True
        save(args.out_dir / "status.json", state)
        with ExitStack() as stack:
            pools = {method: stack.enter_context(ThreadPoolExecutor(workers[method])) for method in methods}
            futures = [pools[method].submit(execute, item, method) for method in methods for item in config["videos"]]
            for future in as_completed(futures):
                future.result()
        if any(v["status"] != "DONE" for v in states.values()):
            state.update(status="FAILED", finished_utc=now(), evaluation_started=False)
            save(args.out_dir / "status.json", state)
            return 1
        # Event labels become inputs only to this separate final evaluator.
        for path, digest in frozen["evaluation_annotation_sha256"].items():
            if sha(path) != digest:
                raise ValueError("Evaluation annotation changed during the detector run: " + path)
        receipt_path = run_dir / "evaluation_receipt.json"
        if receipt_path.exists():
            receipt = read(receipt_path)
            if (receipt.get("run_fingerprint") != frozen["run_fingerprint"]
                    or frozen_methods(receipt) != methods
                    or any(sha(path) != digest for path, digest in receipt["outputs_sha256"].items())):
                raise ValueError("Previous evaluation outputs changed")
        else:
            attempt = run_dir / "evaluation_attempts" / str(time.time_ns())
            command = [sys.executable, str(run_dir / "code/evaluate_accidents.py"), "--manifest", str(run_dir / "evaluation_manifest.json")]
            for method in methods:
                command += ["--predictions", f"{method}={args.out_dir/method/'predictions'}"]
            command += ["--output-dir", str(attempt)]
            state.update(status="EVALUATING", evaluation_started=True)
            save(args.out_dir / "status.json", state)
            with (run_dir / "evaluation.log").open("a") as log:
                result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **CPU_ENV})
            if result.returncode:
                state.update(status="FAILED", evaluation_error=f"Evaluator exit={result.returncode}; see _run/evaluation.log", finished_utc=now())
                save(args.out_dir / "status.json", state)
                return 1
            receipt = {"run_fingerprint": frozen["run_fingerprint"], "methods": list(methods), "completed_utc": now(),
                       "outputs_sha256": {str(p): sha(p) for p in attempt.iterdir() if p.is_file()}, "output_dir": str(attempt)}
            save(receipt_path, receipt)
        symlink_atomic(Path(receipt["output_dir"]), args.out_dir / "evaluation")
        state.update(status="DONE", finished_utc=now(), evaluation_started=True, evaluation_output=str(args.out_dir / "evaluation"))
        save(args.out_dir / "status.json", state)
        return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-config", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--flow-workers", type=int, default=8)
    parser.add_argument("--yolo-workers", type=int, default=2)
    parser.add_argument("--threads-per-worker", type=int, choices=(1, 2), default=2,
                        help="CPU threads per detector worker; frozen for resume (default:2)")
    parser.add_argument("--flow-bg-camera-mode", choices=("fixed", "registered", "refined", "reference"), default="fixed",
                        help="Optical-flow background registration mode; frozen for resume")
    parser.add_argument("--flow-stop-confirmation", choices=("legacy", "fresh"), default="legacy",
                        help="Optical-flow stop clock; frozen for resume")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS),
                        help="Detector methods to run (default: both); selection is frozen for resume")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--video-id", help=argparse.SUPPRESS)
    parser.add_argument("--snapshot-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.out_dir = args.out_dir.resolve()
    args.runtime_config = args.runtime_config.resolve()
    if args.evaluation_manifest:
        args.evaluation_manifest = args.evaluation_manifest.resolve()
    if not args.worker and args.evaluation_manifest is None:
        parser.error("Parent requires the separate --evaluation-manifest")
    if args.worker and not (args.method and args.video_id and args.snapshot_dir):
        parser.error("Internal worker needs method, video-id and snapshot-dir")
    try:
        return worker(args) if args.worker else run_parent(args)
    except RunLocked as exc:
        print(f"Manual evaluation refused: {exc}", file=sys.stderr, flush=True)
        return 2
    except Exception as exc:
        if args.worker:
            # The worker records failures while holding its per-job lock.
            path = None
        elif getattr(args, "_parent_state_started", False):
            path = args.out_dir / "status.json"
        else:
            path = None
        if path is not None:
            save(path, {"status": "FAILED", "error": str(exc), "failed_utc": now(), "cpu_only": True})
        print(f"Manual evaluation failed: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
