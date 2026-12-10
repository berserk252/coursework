"""Independent flow-hole sensitivity presets and repeat-frame handling options."""


HOLE_PRESETS = {
    'standard': {
        'min_passes': 3,
        'ring_ratio': 0.4,
        'max_part_frac': 0.15,
        'confirm_s': 3.0,
        'idle_min_s': 4.0,
        'gap_k': 3.0,
        'arr_min': 2.0,
        'min_cells': 2,
        'edge_px': 24,
    },
    'relaxed': {
        'min_passes': 2,
        'ring_ratio': 0.2,
        'max_part_frac': 0.25,
        'confirm_s': 1.5,
        'idle_min_s': 4.0,
        'gap_k': 3.0,
        'arr_min': 2.0,
        'min_cells': 2,
        'edge_px': 24,
    },
    'sensitive': {
        'min_passes': 1,
        'ring_ratio': 0.1,
        'max_part_frac': 0.5,
        'confirm_s': 1.0,
        'idle_min_s': 2.0,
        'gap_k': 1.5,
        'arr_min': 0.5,
        'min_cells': 1,
        'edge_px': 12,
    },
}

REPEAT_HANDLING = ('fresh', 'legacy')


def add_hole_arguments(parser):
    parser.add_argument(
        '--hole_sensitivity', choices=tuple(HOLE_PRESETS), default=None,
        help='Чувствительность дырок; по умолчанию sensitive для short_accidents, иначе standard')
    parser.add_argument(
        '--repeat_handling', choices=REPEAT_HANDLING, default='fresh',
        help='fresh: учитывать новые измерения; legacy: прежняя обработка повторов кадров')


def _selected_name(args):
    name = getattr(args, 'hole_sensitivity', None)
    if name is None:
        return 'sensitive' if getattr(args, 'profile', 'standard') == 'short_accidents' else 'standard'
    return name


def hole_parameters(args):
    """Return independent detector kwargs, retaining legacy namespace defaults."""
    name = _selected_name(args)
    if name not in HOLE_PRESETS:
        raise ValueError(f'Неизвестная чувствительность дырок: {name}')
    return HOLE_PRESETS[name].copy()


def sensitivity_parameters(args):
    """Return the selected options and effective thresholds for saved evidence."""
    parameters = hole_parameters(args)
    repeat_handling = getattr(args, 'repeat_handling', 'fresh')
    if repeat_handling not in REPEAT_HANDLING:
        raise ValueError(f'Неизвестная обработка повторов кадров: {repeat_handling}')
    return {
        'hole_sensitivity': _selected_name(args),
        'repeat_handling': repeat_handling,
        'hole_parameters': parameters,
    }
