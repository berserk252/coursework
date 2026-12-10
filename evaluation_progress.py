"""Read annotation coverage, reviewer provenance and durable checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from accident_annotations import load_json, validate_geometry, validate_events


def inspect(workspace):
    root = Path(workspace).resolve()
    manifest = load_json(root / 'dataset.json')
    rows = manifest['videos']
    report = {'workspace': str(root), 'videos': len(rows), 'annotations': {}}
    for kind, field in (('roads', 'road_annotation'), ('exclusions', 'exclusion_annotation'),
                        ('events', 'event_annotation')):
        good, missing, invalid, pending = [], [], [], []
        provenance = {'human': 0, 'assistant': 0, 'unspecified': 0}
        for row in rows:
            path = Path(row[field])
            if not path.exists():
                missing.append(row['id'])
                continue
            try:
                data = load_json(path)
                if kind == 'events':
                    validate_events(data, duration_s=row['duration_s'], require_reviewed=False)
                else:
                    validate_geometry(data, kind=kind)
                if data['video'] != row['filename']:
                    raise ValueError('Annotation video differs from manifest')
                if data['frame_size'] != [row['width'], row['height']]:
                    raise ValueError('Annotation frame size differs from manifest')
                if kind == 'events' and data.get('reviewed') is not True:
                    pending.append(row['id'])
                    continue
                good.append(row['id'])
                actor = data.get('reviewer_type', 'unspecified')
                provenance[actor] = provenance.get(actor, 0) + 1
            except (ValueError, TypeError, KeyError, OSError) as error:
                invalid.append({'id': row['id'], 'error': str(error)})
        report['annotations'][kind] = dict(reviewed=len(good), expected=len(rows),
                                          missing=missing, invalid=invalid,
                                          pending=pending, reviewer_counts=provenance,
                                          complete=bool(rows) and len(good) == len(rows))
    registry = root / 'этапы.json'
    skipped = set()
    execution_policy = {}
    if registry.exists():
        registry_data = load_json(registry)
        report['stages'] = registry_data['stages']
        execution_policy = registry_data.get('execution_policy', {})
        for stage in report['stages']:
            if stage.get('status') == 'skipped':
                skipped.add(stage['id'])
                continue
            kind = {1: 'roads', 2: 'exclusions', 3: 'events'}.get(stage['id'])
            if kind:
                state = report['annotations'][kind]
                stage['annotation_progress'] = f"{state['reviewed']}/{state['expected']}"
                if state['complete'] and stage['id'] in (1, 3):
                    stage['status_ru'] = 'Разметка завершена и проверена'
                elif state['complete']:
                    stage['status_ru'] = 'Маски размечены; подключение к детектору предстоит'
                else:
                    stage['status_ru'] += f" ({stage['annotation_progress']})"
    report['annotations']['exclusions']['skipped'] = 2 in skipped
    report['skipped_stages'] = sorted(skipped)
    report['control_videos_in_manifest'] = sum(row.get('label_hint') == 'normal_candidate' for row in rows)
    report['next_stage'] = next((number for number, kind in ((1, 'roads'), (2, 'exclusions'), (3, 'events'))
                                 if number not in skipped and not report['annotations'][kind]['complete']),
                                4 if report['control_videos_in_manifest'] < 22 else 5)
    if report['next_stage'] == 5 and execution_policy.get('classifier_submission_before_detector_runs'):
        training = next((s for s in report.get('stages', []) if s['id'] == 7), {})
        if training.get('training_status') not in ('submitted', 'running', 'complete'):
            report['next_stage'] = 7
            report['next_stage_reason'] = 'Сначала поставить обучение классификатора по указанию пользователя'
    report['execution_policy'] = execution_policy
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    report = inspect(args.workspace)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    print(f"Набор: {report['videos']} видео")
    labels = {'roads': 'Дороги', 'exclusions': 'Исключения', 'events': 'Эталон ДТП'}
    for kind, state in report['annotations'].items():
        if state.get('skipped'):
            print(f"{labels[kind]}: пропущены по указанию пользователя")
            continue
        print(f"{labels[kind]}: {state['reviewed']}/{state['expected']} подтверждено; "
              f"неоднозначных: {len(state['pending'])}; ошибок: {len(state['invalid'])}")
        if kind == 'events' and state['reviewer_counts'].get('assistant'):
            print(f"  Из них AI-разметка: {state['reviewer_counts']['assistant']}; "
                  f"подтверждено человеком: {state['reviewer_counts'].get('human', 0)}")
    print('\nЭтапы (подробности: ЭТАПЫ.txt):')
    for row in report.get('stages', []):
        print(f"{row['id']}. {row['title']} — {row['status_ru']}")
    commands = {1: 'bash разметить_дороги.sh', 2: 'bash разметить_исключения.sh',
                3: 'bash разметить_события.sh'}
    stage = report['next_stage']
    print(f"\nСледующая точка: этап {stage}" + (': ' + commands[stage] if stage in commands else ''))


if __name__ == '__main__':
    main()
