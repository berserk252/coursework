"""Resume paired optical-flow/YOLO runs with separately recorded per-video settings.

Video observations are retained in the configuration for review. Only the numeric
algorithm parameters are passed to detectors; event times are never alarm inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import html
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


METHODS = ('optical_flow', 'yolo_tracking')
FLOW_KEYS = {'road_seconds', 'bg_delay_s', 'incident_s'}
YOLO_KEYS = FLOW_KEYS | {'bg_min_s', 'stationary_s', 'hz', 'imgsz'}
NEURAL = {'torch', 'torchvision', 'ultralytics', 'vehicle_tracker'}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def validate(config):
    videos = config.get('videos', [])
    if not videos:
        raise ValueError('No input videos')
    names = set()
    for item in videos:
        name = item['filename']
        if Path(name).name != name or Path(name).suffix.lower() != '.mp4' or name in names:
            raise ValueError('Duplicate or unsafe video name: ' + name)
        names.add(name)
        if not Path(item['source']).is_absolute() or len(item['sha256']) != 64:
            raise ValueError('Absolute source and SHA256 required: ' + name)
        for method, required in (('optical_flow', FLOW_KEYS), ('yolo_tracking', YOLO_KEYS)):
            params = item[method]
            if set(params) != required:
                raise ValueError(f'{name}: wrong {method} parameters')
            if any(not isinstance(x, (float, int)) or isinstance(x, bool) or
                   not math.isfinite(x) or x <= 0 for x in params.values()):
                raise ValueError(f'{name}: timing/size parameters must be finite and positive')
            if method == 'yolo_tracking' and params['incident_s'] < params['stationary_s']:
                raise ValueError(f'{name}: incident_s shorter than stationary_s')
        if item['frames'] < 2 or item['fps'] <= 0:
            raise ValueError('Unreadable input: ' + name)
    return config


def flow_settings(item):
    return ['--profile', 'short_accidents', *[
        x for k, v in item['optical_flow'].items() for x in ('--' + k, str(v))],
        '--hole_sensitivity', item.get('flow_sensitivity', 'sensitive'),
        '--repeat_handling', 'fresh', '--gate_diagnostics', '1',
        '--road_mode', 'auto', '--max_width', '640', '--cell', '24', '--memory', '.9',
        '--egomotion', '1', '--edges', '1', '--bg', '1', '--bg_diff_frac', '.25',
        '--outputs', 'all', '--debug_masks', '1']


def snapshots(item):
    return sorted({max(1, min(item['frames'] - 1, round(t * item['fps'])))
                   for t in item['snapshot_times_s']})


def worker(config, filename, method, work):
    item = next(x for x in config['videos'] if x['filename'] == filename)
    here = Path(__file__).resolve().parent
    work.mkdir(parents=True, exist_ok=True)
    times = ','.join(str(x / item['fps']) for x in snapshots(item))
    if method == 'optical_flow':
        blocked = []

        class NoNeural(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in NEURAL:
                    blocked.append(fullname)
                    raise ImportError('Neural modules forbidden in optical flow: ' + fullname)

        sys.meta_path.insert(0, NoNeural())
        sys.argv = [str(here / 'flow_polygons.py'), '--video', item['source'],
                    '--out_dir', str(work), '--snapshot_times', times, *flow_settings(item)]
        status = 'failed'
        try:
            print('COMMAND', json.dumps(sys.argv, ensure_ascii=False), flush=True)
            runpy.run_path(sys.argv[0], run_name='__main__')
            status = 'complete'
        finally:
            loaded = sorted(m for m in sys.modules if m.split('.')[0] in NEURAL)
            save(work / 'flow_only_proof.json', {
                'status': status, 'blocked_imports': blocked, 'neural_modules_loaded': loaded,
                'flow_only': status == 'complete' and not blocked and not loaded,
                'parameters': dict(profile='short_accidents', **item['optical_flow']),
                'incident_s': item['optical_flow']['incident_s'], 'debug_masks': True})
    else:
        args = [x for k, v in item['yolo_tracking'].items() for x in ('--' + k, str(v))]
        sys.argv = [str(here / 'track_traffic.py'), '--video', item['source'],
                    '--out_dir', str(work), '--snapshot_times', times,
                    '--model', config['models']['custom'], '--seg_model', config['models']['seg'], *args]
        print('COMMAND', json.dumps(sys.argv, ensure_ascii=False), flush=True)
        runpy.run_path(sys.argv[0], run_name='__main__')


def check_video(path, expected_frames, expected_fps):
    import cv2
    cap = cv2.VideoCapture(str(path))
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame is None or not frame.size:
            raise ValueError('Empty decoded frame: ' + str(path))
        count += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if count != expected_frames or abs(fps - expected_fps) > .001:
        raise ValueError(f'Incomplete video {path}: {count}/{expected_frames}, fps={fps}')
    return {'frames': count, 'fps': fps, 'sha256': sha(path), 'bytes': path.stat().st_size}


def verify_result(work, item, method):
    if method == 'optical_flow':
        from run_polygons_dataset import verify
        data = dict(item, stem=Path(item['filename']).stem, pairs=item['frames'] - 1,
                    rel='.', snapshots=snapshots(item))
        return verify(work, data, {'settings': flow_settings(item)})
    result = json.loads((work / 'summary.json').read_text())
    if result['frames'] != item['frames']:
        raise ValueError('YOLO summary frame count mismatch')
    result['video_verification'] = check_video(work / 'tracking.mp4', item['frames'], item['fps'])
    with (work / 'incidents.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != item['frames'] or [int(r['frame']) for r in rows] != list(range(item['frames'])):
        raise ValueError('YOLO frame statistics incomplete')
    if any(not math.isclose(float(result['parameters'][k]), float(v))
           for k, v in item['yolo_tracking'].items()):
        raise ValueError('YOLO parameters differ from run configuration')
    for index in snapshots(item):
        path = work / f"frame_{index / item['fps']:.2f}s.png"
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError('Missing requested YOLO snapshot: ' + str(path))
    return result


def prepare(config_path, out):
    config = validate(json.loads(config_path.read_text()))
    manifest_path = out / 'служебные_данные/manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['config_sha256'] != sha(config_path):
            raise ValueError('Different configuration; use a new output directory')
        for name, digest in manifest['code_sha256'].items():
            if sha(out / 'служебные_данные/code_snapshot' / name) != digest:
                raise ValueError('Frozen code modified: ' + name)
        return config, manifest
    if (out / 'status.json').exists():
        raise ValueError('Existing status without manifest; use a new output directory')
    audit = out / 'служебные_данные'
    audit.mkdir(parents=True, exist_ok=True)
    snapshot = audit / 'code_snapshot'
    snapshot.mkdir(exist_ok=False)
    here = Path(__file__).resolve().parent
    for path in here.glob('*.py'):
        shutil.copy2(path, snapshot / path.name)
    shutil.copy2(config_path, audit / 'config.json')
    for item in config['videos']:
        if sha(item['source']) != item['sha256']:
            raise ValueError('Source changed: ' + item['filename'])
        if item.get('original_source') and sha(item['original_source']) != item['original_sha256']:
            raise ValueError('Original source changed: ' + item['filename'])
    manifest = {'created_utc': now(), 'config_sha256': sha(config_path),
                'code_sha256': {p.name: sha(p) for p in snapshot.glob('*.py')},
                'model_sha256': {k: sha(p) for k, p in config['models'].items()},
                'total_videos': len(config['videos']), 'total_jobs': 2 * len(config['videos']),
                'methods': list(METHODS), 'event_labels_are_detector_inputs': False,
                'manual_road_annotations': False}
    save(manifest_path, manifest)
    return config, manifest


def write_catalog(config, out, state):
    lines = ['<!doctype html><meta charset="utf-8"><title>Новые видео: поток и YOLO</title>',
             '<style>body{font:16px system-ui;max-width:1400px;margin:32px auto;background:#151922;color:#eee}',
             'a{color:#83cfff}td,th{padding:10px;border:1px solid #444}table{border-collapse:collapse}',
             '.note{max-width:800px;font-size:14px}</style>',
             '<h1>Новые видео: оптический поток и YOLO</h1>',
             '<p>Настройки индивидуальны. Красный кандидат означает длительную остановку с подтверждением фоном; ',
             'факт ДТП оценивается отдельно. Время столкновения из визуального обзора не передаётся детекторам.</p>',
             '<table><tr><th>Видео</th><th>Оптический поток</th><th>YOLO</th><th>Наблюдения и ограничения</th></tr>']
    summary = []
    for item in config['videos']:
        name = item['filename'];stem = Path(name).stem
        cells = ['<td>' + html.escape(name) + '</td>']
        row = {'video': name}
        for method in METHODS:
            record = state['jobs'].get(method + '/' + name, {'status': 'pending'})
            row[method] = record
            params = item[method]
            detail = f"Задержка фона: {params['bg_delay_s']:g} с; простой: {params['incident_s']:g} с"
            link = ('optical_flow/combined/' + name if method == 'optical_flow' else
                    'yolo_tracking/' + stem + '/tracking.mp4')
            text = (f'<a href="{html.escape(link)}">Смотреть</a>' if record['status'] == 'verified'
                    else html.escape(record['status']))
            cells.append(f'<td>{text}<br>{detail}</td>')
        observation = item.get('observation', {})
        cells.append('<td class="note">' + html.escape(observation.get('scene_description_ru', '')) + '<br>' +
                     html.escape(observation.get('limitations_ru', '')) + '</td>')
        lines.append('<tr>' + ''.join(cells) + '</tr>');summary.append(row)
    lines.append('</table>')
    (out / 'каталог.html').write_text('\n'.join(lines))
    save(out / 'summary.json', summary)
    with (out / 'summary.csv').open('w', newline='') as stream:
        table = csv.writer(stream)
        table.writerow(['video', 'method', 'status', 'bg_delay_s', 'incident_s',
                        'frames', 'incident_frames', 'first_incident_s', 'wall_s'])
        for item in config['videos']:
            for method in METHODS:
                row = state['jobs'].get(method + '/' + item['filename'], {'status': 'pending'})
                result = row.get('result', {})
                table.writerow([item['filename'], method, row['status'],
                    item[method]['bg_delay_s'], item[method]['incident_s'], result.get('frames'),
                    result.get('incident_frames', result.get('incident_candidate_frames')),
                    result.get('first_incident_s', result.get('first_incident_candidate_s')), row.get('wall_s')])


def run(config, manifest, out, jobs_flow, jobs_yolo, methods, only):
    audit = out / 'служебные_данные'
    status_path = out / 'status.json'
    state = json.loads(status_path.read_text()) if status_path.exists() else {
        'started_utc': now(), 'jobs': {m + '/' + v['filename']: {'status': 'pending'}
                                     for m in METHODS for v in config['videos']}}
    lock = threading.Lock()

    def persist():
        state['updated_utc'] = now()
        state['counts'] = dict(Counter(r['status'] for r in state['jobs'].values()))
        state['total_jobs'] = len(state['jobs'])
        save(status_path, state)

    state['run_status'] = 'running'
    persist()

    def one(item, method):
        key = method + '/' + item['filename'];stem = Path(item['filename']).stem
        with lock:
            if state['jobs'][key]['status'] == 'verified':
                return
            state['jobs'][key] = {'status': 'running', 'started_utc': now()};persist()
        began = time.monotonic()
        work = out / '.work' / method / stem
        try:
            if work.exists():
                shutil.rmtree(work)
            command = [sys.executable, '-u', str(audit / 'code_snapshot' / Path(__file__).name),
                       '--config', str(audit / 'config.json'), '--out_root', str(out),
                       '--worker', method, '--video', item['filename'], '--work', str(work)]
            log = audit / 'logs' / method / (stem + '.log');log.parent.mkdir(parents=True, exist_ok=True)
            save(log.with_suffix('.command.json'), command)
            env = dict(os.environ, CV_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', OPENCV_FFMPEG_THREADS='1', PYTHONUNBUFFERED='1')
            with log.open('w') as stream:
                subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
            with lock:
                state['jobs'][key]['status'] = 'verifying';persist()
            result = verify_result(work, item, method)
            if sha(item['source']) != item['sha256']:
                raise ValueError('Source changed during run')
            if method == 'yolo_tracking':
                target = out / method / stem;target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise ValueError('Refusing to overwrite published YOLO video: ' + stem)
                work.rename(target)
            else:
                # Check all destinations before moving the first artifact.
                for parent in work.iterdir():
                    if parent.is_dir():
                        for child in parent.iterdir():
                            destination = out / method / parent.name / child.name
                            if destination.exists():
                                raise ValueError('Refusing to overwrite published flow result: ' + str(destination))
                for parent in work.iterdir():
                    if parent.is_dir():
                        target = out / method / parent.name;target.mkdir(parents=True, exist_ok=True)
                        for child in parent.iterdir():
                            destination = target / child.name
                            if destination.exists():
                                raise ValueError('Refusing to overwrite published flow result: ' + str(destination))
                            child.rename(destination)
                    else:
                        target = out / method / 'provenance' / stem / parent.name
                        target.parent.mkdir(parents=True, exist_ok=True);parent.rename(target)
                shutil.rmtree(work)
            with lock:
                state['jobs'][key].update(status='verified', result=result,
                    wall_s=round(time.monotonic() - began, 2), completed_utc=now())
                persist();write_catalog(config, out, state)
            print('VERIFIED', key, flush=True)
        except Exception as error:
            with lock:
                state['jobs'][key].update(status='failed', error=str(error), completed_utc=now());persist()
            print('FAILED', key, repr(error), flush=True)

    selected = [v for v in config['videos'] if not only or v['filename'] in only]
    # Separate pools keep a fixed CPU allowance for each independent method.
    with ThreadPoolExecutor(max_workers=jobs_flow) as flow_pool, ThreadPoolExecutor(max_workers=jobs_yolo) as yolo_pool:
        pools = {'optical_flow': flow_pool, 'yolo_tracking': yolo_pool}
        futures = [pools[m].submit(one, v, m) for m in methods for v in selected]
        for future in as_completed(futures):
            future.result()
    for item in config['videos']:
        if sha(item['source']) != item['sha256']:
            raise ValueError('Original source changed: ' + item['filename'])
        if item.get('original_source') and sha(item['original_source']) != item['original_sha256']:
            raise ValueError('Original source changed: ' + item['filename'])
    for kind, path in config['models'].items():
        if sha(path) != manifest['model_sha256'][kind]:
            raise ValueError('Model weights changed: ' + kind)
    state['run_status'] = ('complete' if all(r['status'] == 'verified' for r in state['jobs'].values())
                           else 'failed' if any(r['status'] == 'failed' for r in state['jobs'].values())
                           else 'partial')
    state['completed_utc'] = now();persist();write_catalog(config, out, state)
    print(state['run_status'].upper(), state['counts'], flush=True)
    return 1 if state['run_status'] == 'failed' else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out_root', type=Path, required=True)
    ap.add_argument('--jobs_flow', type=int, default=2)
    ap.add_argument('--jobs_yolo', type=int, default=1)
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    ap.add_argument('--only', nargs='*', help='Exact source filenames for a pilot or retry')
    ap.add_argument('--prepare_only', action='store_true')
    ap.add_argument('--worker', choices=METHODS)
    ap.add_argument('--video')
    ap.add_argument('--work', type=Path)
    args = ap.parse_args()
    if args.worker:
        worker(validate(json.loads(args.config.read_text())), args.video, args.worker, args.work)
        return 0
    if min(args.jobs_flow, args.jobs_yolo) < 1:
        ap.error('Worker counts must be positive')
    out = args.out_root.resolve()
    (out / 'служебные_данные').mkdir(parents=True, exist_ok=True)
    run_lock = (out / 'служебные_данные/run.lock').open('a')
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        ap.error('Another process is already running in this output directory')
    config, manifest = prepare(args.config.resolve(), out)
    if args.only and not set(args.only) <= {x['filename'] for x in config['videos']}:
        ap.error('Unknown video in --only')
    if not args.prepare_only:
        return run(config, manifest, out, args.jobs_flow, args.jobs_yolo, args.methods, args.only)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
