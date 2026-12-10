"""Prepare a review queue from existing sources; never invent human labels."""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare(baseline_config, output_root, controls_json=None):
    base = json.loads(Path(baseline_config).read_text())
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    videos_dir = root / 'исходные_видео'
    videos_dir.mkdir(exist_ok=True)
    cache = root / 'источники'
    cache.mkdir(exist_ok=True)
    geometry = root / 'разметка'
    for name in ('дороги', 'исключения', 'события'):
        (geometry / name).mkdir(parents=True, exist_ok=True)
    rows = []
    used = set()

    def add(item, hint, prefix=''):
        source = Path(item['source']).resolve(strict=True)
        ident = prefix + Path(item.get('filename', source.name)).stem
        if ident in used or not ident or Path(ident).name != ident:
            raise ValueError('Duplicate/unsafe video id: ' + ident)
        used.add(ident)
        filename = ident + '.mp4'
        digest = sha256(source)
        if item.get('sha256') and digest != item['sha256']:
            raise ValueError('Source changed: ' + str(source))
        cached_source = cache / filename
        if cached_source.exists():
            if not cached_source.is_file() or sha256(cached_source) != digest:
                raise ValueError('Existing input cache differs: ' + str(cached_source))
        else:
            try:
                os.link(source, cached_source)
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
                shutil.copy2(source, cached_source)
        target = videos_dir / filename
        if target.is_symlink():
            if target.resolve() != cached_source:
                if sha256(target) != digest:
                    raise ValueError('Existing input link differs: ' + str(target))
                temporary = target.with_suffix('.link.tmp')
                if temporary.exists() or temporary.is_symlink():
                    raise ValueError('Temporary input link exists: ' + str(temporary))
                temporary.symlink_to(cached_source)
                temporary.replace(target)
        elif target.exists():
            raise ValueError('Refusing to replace existing input: ' + str(target))
        else:
            target.symlink_to(cached_source)
        row = {key: item[key] for key in ('width', 'height', 'fps', 'frames', 'duration_s')}
        row.update(id=ident, filename=filename, source=str(target),
                   original_source=str(item.get('original_source', source)),
                   prepared_source=str(cached_source), upstream_source=str(source),
                   sha256=digest, label_hint=hint,
                   camera_group=item.get('camera_group', ident),
                   camera_group_reviewed=False,
                   road_annotation=str(geometry / 'дороги' / (ident + '.json')),
                   exclusion_annotation=str(geometry / 'исключения' / (ident + '.json')),
                   event_annotation=str(geometry / 'события' / (ident + '.json')),
                   optical_flow=item.get('optical_flow', {'road_seconds': 10., 'bg_delay_s': 2.5, 'incident_s': 4.}),
                   flow_sensitivity='sensitive',
                   yolo_tracking=item.get('yolo_tracking', {'road_seconds': 10., 'bg_delay_s': 2.5,
                       'bg_min_s': 2., 'stationary_s': 2., 'incident_s': 4., 'hz': 4., 'imgsz': 1280}))
        cached = Path(baseline_config).resolve().parents[1] / 'yolo_tracking' / Path(item.get('filename', '')).stem
        # Baseline config is <run>/служебные_данные/config.json.
        if hint == 'accident_candidate' and (cached / 'tracks.csv').is_file():
            row['cached_yolo_tracks'] = str(cached / 'tracks.csv')
        if item.get('selection_reason'):
            row['selection_reason'] = item['selection_reason']
        row['source_provenance'] = {key: item[key] for key in (
            'dataset', 'source_url', 'dataset_documentation_url', 'paper_url', 'citation', 'license',
            'original_sequence', 'original_sequence_frames', 'original_sequence_duration_s',
            'source_frame_start_1based', 'source_frame_end_1based', 'source_start_s', 'source_end_s',
            'camera_group_basis', 'review_scope', 'contact_sheet') if key in item}
        rows.append(row)

    for item in base['videos']:
        add(item, 'accident_candidate')
    positive_rows = list(rows)
    if controls_json:
        controls = json.loads(Path(controls_json).read_text())
        if isinstance(controls, dict):
            controls = controls.get('videos', controls.get('candidates', []))
        for item in controls:
            if item.get('include_main', True):
                add(item, 'normal_candidate', 'normal_')
    common = dict(schema_version=1, models=base.get('models', {}),
                  baseline_config=str(Path(baseline_config).resolve()),
                  annotation_semantics='Only reviewed=true event references are eligible for evaluation; reviewer_type and human_reviewed distinguish assistant visual references from human verification. label_hint is not a label; reviewed=false is unresolved, never negative.',
                  comparison_methods=['optical_flow', 'yolo_vectors', 'scene_classifier'],
                  training_budget={'gpu': 'H100', 'gpu_count': 1, 'max_session_hours': 8},
                  detector_uses_event_labels=False)
    existing_manifest = root / 'dataset.json'
    if existing_manifest.is_file():
        existing = json.loads(existing_manifest.read_text())
        if 'analysis_policy' in existing:
            common['analysis_policy'] = existing['analysis_policy']
    if controls_json:
        common['controls_manifest'] = str(Path(controls_json).resolve())
        common['controls_manifest_sha256'] = sha256(controls_json)
    for filename, videos in (('dataset_accidents.json', positive_rows), ('dataset.json', rows)):
        destination = root / filename
        temporary = destination.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(dict(common, videos=videos), ensure_ascii=False, indent=2) + '\n')
        temporary.replace(destination)
    print(json.dumps({'manifest': str(root / 'dataset.json'), 'videos': len(rows),
                      'accident_candidates': len(positive_rows), 'controls': len(rows)-len(positive_rows),
                      'human_annotations_created': 0}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-config', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--controls-json', type=Path)
    args = parser.parse_args()
    prepare(args.baseline_config, args.output_root, args.controls_json)


if __name__ == '__main__':
    main()
