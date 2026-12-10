"""Local CPU replay of saved YOLO velocities, without models or event labels.

Freshness is read from the saved frame statistics, not inferred from the
presence of track rows. Output is a separate field-estimation experiment;
incident decisions and accident metrics are neither read nor recomputed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import csv
import fcntl
import hashlib
import importlib.abc
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import cv2
import numpy as np

from accident_annotations import load_json, validate_geometry
from divergence_curl import default_cell
from road_parts import RoadParts
from tracked_field_bridge import ReconstructedDivCurl, observed_track_points
from tracked_velocity_field import TrackedVelocityField

DEFAULT_WORKSPACE = Path('/home/naar/Desktop/Lessons/Diplom work/Оценка_ДТП_10_12_2026')
NEURAL = {'torch', 'torchvision', 'ultralytics', 'vehicle_tracker', 'yolo_velocity_source'}
TIME_TOLERANCE_S = .000501  # original stats CSV uses three decimal places
SAFE_VIDEO_KEYS = {'id', 'filename', 'width', 'height', 'fps', 'frames', 'duration_s', 'sha256',
    'source', 'road_annotation', 'road_annotation_sha256', 'optical_flow', 'flow_sensitivity',
    'yolo_options', 'snapshot_times_s'}
CSV_FIELDS = ['frame', 'time_s', 'source_valid', 'cut', 'velocity_observed', 'observation_state',
    'track_rows', 'usable_track_points', 'field_quantity', 'field_estimator', 'estimated_cells',
    'manual_part_grid_cells', 'coverage', 'estimate_age_s', 'confidence_mean', 'confidence_min',
    'div_mean_per_s', 'div_min_per_s', 'div_max_per_s', 'curl_mean_per_s', 'curl_abs_mean_per_s',
    'curl_abs_max_per_s', 'effective_sample_size_mean', 'effective_sample_size_min',
    'condition_number_max', 'residual_rms_px_s_mean', 'spatial_fit_reused', 'reason_counts', 'part_stats_json']


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def flag(value, label):
    if value is True or str(value).lower() in ('true', '1'):
        return True
    if value is False or str(value).lower() in ('false', '0'):
        return False
    raise ValueError('Invalid boolean ' + label)


def safe_name(value):
    return (isinstance(value, str) and bool(value) and Path(value).name == value
            and value not in ('.', '..') and '\\' not in value and not any(ord(c) < 32 for c in value))


def load_runtime(path):
    document = load_json(path)
    if (not isinstance(document, dict) or set(document) != {'schema_version',
            'event_labels_are_detector_inputs', 'models', 'videos', 'model_sha256'}
            or type(document['schema_version']) is not int or document['schema_version'] != 1
            or document['event_labels_are_detector_inputs'] is not False):
        raise ValueError('Expected the safe frozen runtime whitelist, without event/label fields')
    ids = set()
    for item in document['videos']:
        if set(item) != SAFE_VIDEO_KEYS or not safe_name(item['id']) or not safe_name(item['filename']):
            raise ValueError('Unsafe or unexpected runtime video keys')
        if item['id'] in ids:
            raise ValueError('Duplicate runtime video ID')
        ids.add(item['id'])
        if (any(type(item[k]) is not int or item[k] < 1 for k in ('width', 'height', 'frames'))
                or not math.isfinite(item['fps']) or item['fps'] <= 0):
            raise ValueError('Invalid runtime geometry or frame rate')
    if not ids:
        raise ValueError('No runtime videos')
    return document


def check_time(row, item, label, tolerance=TIME_TOLERANCE_S):
    try:
        frame = int(row['frame'])
        stamp = float(row['time_s'])
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError('Invalid frame/time in ' + label) from exc
    if str(frame) != str(row['frame']) or not 0 <= frame < item['frames']:
        raise ValueError('Source frame index outside declared range in ' + label)
    exact = frame / item['fps']
    if not math.isfinite(stamp) or abs(stamp - exact) > tolerance:
        raise ValueError(f'CSV time differs from frame/fps beyond {tolerance}s in {label}')
    return frame, exact, abs(stamp - exact)


def read_replay_inputs(stats_path, tracks_path, item):
    stats, tracks = {}, defaultdict(list)
    previous_stats = None
    errors = {'stats_max_absolute_rounding_s': 0., 'tracks_max_absolute_rounding_s': 0.}
    with Path(stats_path).open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'frame', 'time_s', 'valid', 'cut', 'velocity_observed'}.issubset(reader.fieldnames or []):
            raise ValueError('Stats CSV lacks explicit freshness/validity columns')
        for raw in reader:
            index, exact, error = check_time(raw, item, str(stats_path))
            if index in stats or (previous_stats is not None and index != previous_stats + 1):
                raise ValueError('Stats frame indices are duplicated or unsorted')
            previous_stats = index
            stats[index] = dict(frame=index, time_s=exact, valid=flag(raw['valid'], 'valid'),
                cut=flag(raw['cut'], 'cut'), observed=flag(raw['velocity_observed'], 'velocity_observed'))
            errors['stats_max_absolute_rounding_s'] = max(errors['stats_max_absolute_rounding_s'], error)
    if list(stats) not in (list(range(item['frames'])), list(range(1, item['frames']))):
        raise ValueError('Stats CSV does not cover every post-initial source frame')
    previous = -1
    with Path(tracks_path).open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'frame', 'time_s', 'fresh_observation', 'velocity_valid', 'track_id', 'part',
            'confidence', 'support_area_px', 'x1_source_px', 'y1_source_px', 'x2_source_px',
            'y2_source_px', 'vx_px_s', 'vy_px_s'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Saved tracks lack the velocity-source schema')
        for raw in reader:
            index, exact, error = check_time(raw, item, str(tracks_path))
            if index < previous or not flag(raw['fresh_observation'], 'fresh_observation'):
                raise ValueError('Tracks must contain sorted fresh observations only')
            previous = index
            raw = dict(raw)
            raw['time_s'] = exact  # authoritative frame index; remove CSV rounding
            tracks[index].append(raw)
            errors['tracks_max_absolute_rounding_s'] = max(errors['tracks_max_absolute_rounding_s'], error)
    for index, rows in tracks.items():
        if index in stats and (not stats[index]['observed'] or not stats[index]['valid'] or stats[index]['cut']):
            raise ValueError(f'Track observations contradict stats freshness/validity at frame {index}')
    return stats, dict(tracks), errors


class NoNeural(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.blocked = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in NEURAL:
            self.blocked.append(fullname)
            raise ImportError('Neural modules forbidden in cached field replay: ' + fullname)


@contextmanager
def no_neural():
    guard = NoNeural()
    if any(name.split('.')[0] in NEURAL for name in sys.modules):
        raise RuntimeError('Replay process already loaded a neural module')
    sys.meta_path.insert(0, guard)
    try:
        yield guard
    finally:
        sys.meta_path.remove(guard)


def resolve_asset(candidates, expected_sha):
    checked = set()
    for candidate in candidates:
        path = Path(candidate)
        if not path.is_file() or path.resolve() in checked:
            continue
        checked.add(path.resolve())
        if sha(path) == expected_sha:
            return path.resolve()
    raise ValueError('No local asset matches frozen SHA256: ' + ', '.join(str(p) for p in candidates))


def geometry(item, settings_path, road_path, base_cell):
    settings = load_json(settings_path)
    source_size = (item['width'], item['height'])
    if (settings.get('source_size') != list(source_size) or settings.get('road_mode') != 'manual'
            or settings.get('velocity_source') != 'yolo_tracks' or abs(settings['fps'] - item['fps']) > 1e-9):
        raise ValueError('Run settings differ from the source/manual-road contract')
    resized = tuple(settings['resized_size'])
    if len(resized) != 2 or any(type(v) is not int or v < 2 for v in resized):
        raise ValueError('Missing actual pre-crop resize dimensions')
    processed = (resized[0] - resized[0] % 2, resized[1] - resized[1] % 2)
    scale = (resized[0] / source_size[0], resized[1] / source_size[1])
    road_document = validate_geometry(load_json(road_path), kind='roads')
    if road_document['frame_size'] != list(source_size):
        raise ValueError('Road frame_size differs from source')
    road = RoadParts(road_document['parts'], road_document['video'], road_document['frame_size'])
    labels = road.label_map(*processed)
    return settings, road, labels, resized, processed, scale, default_cell(processed[0], base_cell)


def number_stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(count=0, mean=None, min=None, max=None)
    return dict(count=int(len(values)), mean=float(values.mean()), min=float(values.min()), max=float(values.max()))


def category_summary(categories):
    result = {}
    for name, counts in categories.items():
        counts = dict(counts)
        denominator = counts.get('manual_part_frame_cells', 0)
        counts['coverage'] = counts.get('estimated_frame_cells', 0) / denominator if denominator else 0.
        counts['fraction_of_frames_with_estimate'] = counts.get('frames_with_estimate', 0) / counts['frames'] if counts.get('frames') else 0.
        result[name] = counts
    return result


def frame_record(index, item, valid, cut, observed, state, rows, points, dc):
    estimate = dc.last_estimate
    active = dc.active
    count = int(active.sum())
    road_cells = int((estimate.grid_part >= 0).sum())
    div, curl = number_stats(dc.div[active]), number_stats(dc.rot[active])
    confidence = number_stats(estimate.confidence[active])
    effective = number_stats(estimate.effective_sample_size[active])
    condition = number_stats(estimate.condition_number[active])
    residual = number_stats(estimate.residual_rms_px_s[active])
    part_stats = {}
    for part in np.unique(estimate.grid_part[estimate.grid_part >= 0]):
        domain = estimate.grid_part == part
        selected = domain & active
        part_stats[str(int(part))] = dict(estimated_cells=int(selected.sum()), grid_cells=int(domain.sum()),
            div_mean_per_s=number_stats(dc.div[selected])['mean'],
            curl_mean_per_s=number_stats(dc.rot[selected])['mean'],
            curl_abs_mean_per_s=number_stats(np.abs(dc.rot[selected]))['mean'])
    return dict(frame=index, time_s=index / item['fps'], source_valid=valid, cut=cut,
        velocity_observed=observed, observation_state=state, track_rows=len(rows),
        usable_track_points=len(points) if points is not None else None,
        field_quantity=dc.field_quantity, field_estimator=dc.field_estimator,
        estimated_cells=count, manual_part_grid_cells=road_cells,
        coverage=count / road_cells if road_cells else 0., estimate_age_s=estimate.age_s,
        confidence_mean=confidence['mean'], confidence_min=confidence['min'],
        div_mean_per_s=div['mean'], div_min_per_s=div['min'], div_max_per_s=div['max'],
        curl_mean_per_s=curl['mean'], curl_abs_mean_per_s=(float(np.abs(dc.rot[active]).mean()) if count else None),
        curl_abs_max_per_s=(float(np.abs(dc.rot[active]).max()) if count else None),
        effective_sample_size_mean=effective['mean'], effective_sample_size_min=effective['min'],
        condition_number_max=condition['max'], residual_rms_px_s_mean=residual['mean'],
        spatial_fit_reused=bool(estimate.diagnostics.get('reused_spatial_fit', False)),
        reason_counts=json.dumps(estimate.diagnostics['reason_counts'], sort_keys=True),
        part_stats_json=json.dumps(part_stats, sort_keys=True, allow_nan=False))


def snapshot(source_path, index, item, processed, resized, road, dc, path):
    # Only three indexed seeks are made per video. No sequential source-video
    # processing or model inference is performed for previews.
    from flow_canvas import Text, field_canvas
    capture = cv2.VideoCapture(str(source_path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, original = capture.read()
        if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
            raise ValueError('Cannot extract requested source snapshot frame')
    finally:
        capture.release()
    frame = cv2.resize(original, resized, interpolation=cv2.INTER_AREA)[:processed[1], :processed[0]]
    text = Text()
    left = frame.copy()
    road.draw(left, text, thickness=1, size=11)
    div = field_canvas(*processed, frame, dc, 'div', text, edges=True)
    curl = field_canvas(*processed, frame, dc, 'rot', text, edges=True)
    body = np.hstack([left, div, curl])
    header = np.full((28, body.shape[1], 3), 255, np.uint8)
    text.draw(header, f"{item['id']} | frame {index} | t={index / item['fps']:.3f}s | source | estimated div(v) | estimated curl(v) [1/s]", 5, 5, size=14)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), np.vstack([header, body])):
        raise ValueError('Could not write source snapshot')
    return dict(frame=index, time_s=index / item['fps'], path=str(path), sha256=sha(path))


def _replay_one(task):
    started = time.monotonic()
    cv2.setNumThreads(1)
    item, options = task['item'], task['options']
    workspace, results, output = (Path(options[k]) for k in ('workspace', 'results', 'output_dir'))
    ident, stem = item['id'], Path(item['filename']).stem
    job = results / 'yolo_vectors/jobs' / ident
    tracks_path, stats_path = job / 'yolo_tracks.csv', job / 'stats' / (stem + '.csv')
    settings_path = job / 'run_settings' / (stem + '.json')
    road_path = resolve_asset([Path(options['roads_dir']) / Path(item['road_annotation']).name,
        workspace / 'пакет_прогона_YSU/annotations/roads' / Path(item['road_annotation']).name,
        Path(item['road_annotation'])], item['road_annotation_sha256'])
    source_path = resolve_asset([Path(options['video_dir']) / item['filename'],
        workspace / 'источники' / item['filename'], Path(item['source'])], item['sha256'])
    inputs = {name:dict(path=str(path.resolve()), sha256=sha(path)) for name, path in
        [('tracks', tracks_path), ('stats', stats_path), ('run_settings', settings_path),
         ('road', road_path), ('source_video', source_path)]}
    settings, road, labels, resized, processed, scale, cell = geometry(item, settings_path, road_path, options['base_cell'])
    contract = dict(run_fingerprint=task['run_fingerprint'], video_id=ident, inputs=inputs)
    video_fingerprint = fingerprint(contract)
    receipt_path = output / 'per_video' / (ident + '.json')
    csv_path = output / 'per_frame' / (ident + '.csv')
    if receipt_path.exists():
        receipt = load_json(receipt_path)
        if (options['resume'] and receipt.get('video_fingerprint') == video_fingerprint
                and csv_path.is_file() and sha(csv_path) == receipt['per_frame_csv_sha256']
                and receipt.get('neural_import_guard') == dict(status='complete', blocked_imports=[], neural_modules_loaded=[])
                and all(Path(s['path']).is_file() and sha(s['path']) == s['sha256'] for s in receipt['snapshots'])):
            return {**receipt, 'resumed': True}
        raise ValueError('Existing video output differs or resume was not requested: ' + ident)
    stats, tracks, rounding = read_replay_inputs(stats_path, tracks_path, item)
    estimator = TrackedVelocityField(labels, cell=cell, source_scale_xy=scale,
        max_age_s=min(.4, 1.6 / item['yolo_options']['hz']))
    dc = ReconstructedDivCurl(estimator, cell=cell, fps=item['fps'], memory=options['memory'])
    categories = defaultdict(Counter)
    reasons = Counter()
    snapshots = []
    requested = {min(item['frames'] - 1, max(0, round(item['frames'] * fraction)))
                 for fraction in (.1, .5, .9)} if options['snapshots'] else set()
    per_part = {str(part):Counter() for part in np.unique(labels[labels >= 0])}
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = csv_path.with_name(csv_path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, CSV_FIELDS)
        writer.writeheader()
        for index in range(item['frames']):
            rows = tracks.get(index, [])
            if index in stats:
                source = stats[index]
                valid, cut, observed = source['valid'], source['cut'], source['observed']
                state = 'invalid' if cut or not valid else ('fresh' if observed else 'held')
            else:
                # Legacy stats omit frame zero. A CSV bootstrap observation is
                # explicit; absence of rows cannot establish detector freshness.
                valid, cut, observed = (True, False, True) if rows else (None, False, None)
                state = 'bootstrap'
            exact = index / item['fps']
            if cut or valid is False:
                points = []
                dc.update_observations(exact, points, valid=False)
            else:
                points = observed_track_points(rows, scale, exact) if (observed or index == 0) else None
                dc.update_observations(exact, points)
            record = frame_record(index, item, valid, cut, observed, state, rows, points, dc)
            writer.writerow(record)
            counter = categories[state]
            counter['frames'] += 1
            counter['manual_part_frame_cells'] += record['manual_part_grid_cells']
            counter['estimated_frame_cells'] += record['estimated_cells']
            counter['frames_with_estimate'] += record['estimated_cells'] > 0
            counter['reused_spatial_fit_frames'] += record['spatial_fit_reused']
            reasons.update(dc.last_estimate.diagnostics['reason_counts'])
            for part in per_part:
                domain = dc.last_estimate.grid_part == int(part)
                per_part[part]['manual_part_frame_cells'] += int(domain.sum())
                per_part[part]['estimated_frame_cells'] += int((domain & dc.active).sum())
            if index in requested:
                snap_path = output / 'snapshots' / ident / f'{index:06d}_{exact:.3f}s.png'
                snapshots.append(snapshot(source_path, index, item, processed, resized, road, dc, snap_path))
    temporary.replace(csv_path)
    total_frames = sum(v['frames'] for v in categories.values())
    estimated_cells = sum(v['estimated_frame_cells'] for v in categories.values())
    manual_cells = sum(v['manual_part_frame_cells'] for v in categories.values())
    report = dict(schema_version=1, status='complete', frames=total_frames,
        fps=item['fps'], duration_s=item['duration_s'], include_frame_zero=True,
        video_fingerprint=video_fingerprint, **contract, source_size=[item['width'], item['height']],
        resized_size=list(resized), processing_size=list(processed), source_scale_xy=list(scale),
        field_quantity=dc.field_quantity, derivative_coordinates='original source image pixels',
        derivative_units='1/s', estimator=dc.metadata(), rounding=rounding,
        categories=category_summary(categories),
        reason_counts=dict(reasons), within_part_reason_counts={key:value for key,value in reasons.items() if key != 'outside_manual_part'},
        per_part={key:dict(value) for key,value in per_part.items()},
        estimated_frame_cells=estimated_cells, manual_part_frame_cells=manual_cells,
        coverage=estimated_cells / manual_cells if manual_cells else 0.,
        per_frame_csv=str(csv_path), per_frame_csv_sha256=sha(csv_path), snapshots=snapshots,
        event_labels_used=False, model_inference=False, gpu_used=False,
        alarm_metrics_recomputed=False, elapsed_s=round(time.monotonic() - started, 3))
    return report


def replay_one(task):
    output = Path(task['options']['output_dir'])
    lock_path = output / 'locks' / (task['item']['id'] + '.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with no_neural() as guard:
            report = _replay_one(task)
            loaded = sorted(name for name in sys.modules if name.split('.')[0] in NEURAL)
            if guard.blocked or loaded:
                raise RuntimeError('Replay attempted neural imports')
            if not report.get('resumed'):
                report['neural_import_guard'] = dict(status='complete', blocked_imports=[], neural_modules_loaded=[])
                save(output / 'per_video' / (task['item']['id'] + '.json'), report)
            return report


def code_hashes():
    root = Path(__file__).resolve().parent
    names = ['replay_tracked_fields.py', 'tracked_velocity_field.py', 'tracked_field_bridge.py',
             'road_parts.py', 'accident_annotations.py', 'divergence_curl.py', 'flow_filters.py', 'flow_canvas.py']
    return {name:sha(root / name) for name in names}


def run(args):
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OPENCV_FFMPEG_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'threads;1'
    workspace, results, output = args.workspace.resolve(), args.results.resolve(), args.output_dir.resolve()
    runtime_path = results / '_run/runtime_config.json'
    runtime = load_runtime(runtime_path)
    by_id = {v['id']:v for v in runtime['videos']}
    selected = args.only or list(by_id)
    if len(set(selected)) != len(selected) or any(i not in by_id for i in selected):
        raise ValueError('Unknown/duplicate requested video IDs')
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'replay.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        options = dict(workspace=str(workspace), results=str(results), output_dir=str(output),
            roads_dir=str(args.roads_dir.resolve()), video_dir=str(args.video_dir.resolve()),
            base_cell=args.base_cell, memory=args.memory, snapshots=args.snapshots, resume=args.resume)
        defaults = TrackedVelocityField(np.zeros((24, 24), np.int16), cell=24).metadata()
        contract = dict(schema_version=1, safe_runtime=str(runtime_path), runtime_sha256=sha(runtime_path),
            selected_video_ids=selected, runtime_videos=len(by_id), code_sha256=code_hashes(),
            parameters=dict(base_cell=args.base_cell, memory=args.memory, estimator_defaults=defaults,
                max_age_policy='min(0.4,1.6/inference_hz)', snapshots=args.snapshots,
                snapshot_policy='round(source_frames*fraction), fractions 0.1/0.5/0.9, clipped to source range',
                csv_rounding_tolerance_s=TIME_TOLERANCE_S,
                timestamp_policy='frame/fps exact after validating saved CSV rounding',
                bootstrap_policy='frame0 from explicit track rows; absent rows mean unknown freshness, empty cold start'),
            event_labels_used=False, model_inference=False, gpu_used=False, alarm_metrics_recomputed=False,
            legacy_quantity='occupancy_weighted_motion_q', new_quantity='conditional_velocity_v')
        run_fingerprint = fingerprint(contract)
        manifest_path = output / 'replay_manifest.json'
        if manifest_path.exists():
            old = load_json(manifest_path)
            if not args.resume or old['run_fingerprint'] != run_fingerprint:
                raise ValueError('Output already exists or frozen code/parameters changed; use a new output directory')
        else:
            save(manifest_path, dict(contract, run_fingerprint=run_fingerprint, created_utc=now()))
        tasks = [dict(item=by_id[ident], options=options, run_fingerprint=run_fingerprint) for ident in selected]
        completed = []
        save(output / 'replay_status.json', dict(status='running', complete=0,
            selected=len(tasks), updated_utc=now(), run_fingerprint=run_fingerprint))
        if args.workers == 1:
            results_iterator = map(replay_one, tasks)
            pool = None
        else:
            pool = ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn'))
            futures = [pool.submit(replay_one, task) for task in tasks]
            results_iterator = (future.result() for future in as_completed(futures))
        try:
            for report in results_iterator:
                completed.append(report)
                status = dict(status='running', complete=len(completed), selected=len(tasks),
                    last_video=report['video_id'], updated_utc=now(), run_fingerprint=run_fingerprint)
                save(output / 'replay_status.json', status)
                print(json.dumps(status), flush=True)
        except Exception as exc:
            save(output / 'replay_status.json', dict(status='failed', complete=len(completed),
                selected=len(tasks), failed_utc=now(), error=str(exc), run_fingerprint=run_fingerprint))
            raise
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        categories = defaultdict(Counter)
        reasons = Counter()
        for report in completed:
            for category, counters in report['categories'].items():
                categories[category].update({key:value for key,value in counters.items()
                    if key not in ('coverage', 'fraction_of_frames_with_estimate')})
            reasons.update(report['reason_counts'])
        estimated = sum(v['estimated_frame_cells'] for v in categories.values())
        manual = sum(v['manual_part_frame_cells'] for v in categories.values())
        summary = dict(status='complete', completed_utc=now(), run_fingerprint=run_fingerprint,
            runtime_videos=len(by_id), selected_videos=len(selected), completed_videos=len(completed),
            all_runtime_videos_replayed=set(selected)==set(by_id), source_frames=sum(v['frames'] for v in completed),
            estimated_frame_cells=estimated, manual_part_frame_cells=manual,
            coverage=estimated/manual if manual else 0.,
            coverage_denominator='manual-part grid cells times original source frames, including frame zero',
            categories=category_summary(categories), reason_counts=dict(reasons),
            within_part_reason_counts={key:value for key,value in reasons.items() if key != 'outside_manual_part'},
            videos=[dict(video_id=v['video_id'], frames=v['frames'], coverage=v['coverage'],
                per_frame_csv_sha256=v['per_frame_csv_sha256'], video_fingerprint=v['video_fingerprint']) for v in sorted(completed,key=lambda v:v['video_id'])],
            event_labels_used=False, model_inference=False, gpu_used=False, alarm_metrics_recomputed=False,
            units='1/s in original source-image coordinates', field_quantity='conditional_velocity_v',
            comparison_caution='This differs from unchanged legacy occupancy-weighted motion q; estimated support is not raw observed vehicle support.',
            limitations=['Confidence is diagnostic, not a calibrated probability.',
                'Insufficient or collinear tracks and geometry gates legitimately leave unavailable cells.',
                'Held spatial anchors are not advected and expire at the declared TTL.',
                'Frame-zero freshness is not stored in legacy stats; absent initial rows remain explicitly unknown.'])
        save(output / 'replay_summary.json', summary)
        save(output / 'replay_status.json', dict(status='complete', complete=len(completed), selected=len(tasks), run_fingerprint=run_fingerprint))
        print(json.dumps({k:v for k,v in summary.items() if k not in ('videos','categories','reason_counts','limitations')}), flush=True)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument('--results', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--roads-dir', type=Path)
    parser.add_argument('--video-dir', type=Path)
    parser.add_argument('--only', nargs='+', help='Exact IDs for a smoke or selected subset')
    parser.add_argument('--workers', type=int, choices=(1,2,3,4), default=4)
    parser.add_argument('--base-cell', type=int, default=24)
    parser.add_argument('--memory', type=float, default=.9)
    parser.add_argument('--snapshots', action='store_true', help='Extract only three uniform source snapshots per video')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.results = args.results or args.workspace / 'результаты_ручные_дороги_CPU_10_12_2026'
    args.output_dir = args.output_dir or args.workspace / 'восстановление_поля_YOLO_10_12_2026'
    args.roads_dir = args.roads_dir or args.workspace / 'разметка/дороги'
    args.video_dir = args.video_dir or args.workspace / 'исходные_видео'
    if args.base_cell < 1 or not math.isfinite(args.memory) or not 0 <= args.memory <= 1:
        parser.error('Invalid grid cell or memory')
    run(args)


if __name__ == '__main__':
    main()
