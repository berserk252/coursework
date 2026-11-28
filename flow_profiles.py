"""CLI defaults for the standard flow algorithm and short accident experiments."""
import argparse
import math


PROFILES = {
    'standard': {'road_seconds': 10., 'bg_delay_s': 12., 'incident_s': 20.},
    'short_accidents': {'road_seconds': 10., 'bg_delay_s': 4., 'incident_s': 6.},
}


def add_profile_arguments(parser):
    parser.add_argument('--profile', choices=tuple(PROFILES), default='standard',
                        help='standard: 10/12/20 с; short_accidents: экспериментальные 10/4/6 с')
    parser.add_argument('--road_seconds', type=float, default=None,
                        help='Окно автоматической калибровки сцены, с; перекрывает профиль')
    parser.add_argument('--bg_delay_s', type=float, default=None,
                        help='Задержка пополнения фона, с; перекрывает профиль')
    parser.add_argument('--incident_s', type=float, default=None,
                        help='Собственное время устойчивой области до «ДТП?», с; перекрывает профиль')


def apply_profile(args):
    """Fill missing values only, including legacy programmatic namespaces."""
    profile = getattr(args, 'profile', 'standard')
    if profile not in PROFILES:
        raise ValueError(f'Неизвестный профиль: {profile}')
    args.profile = profile
    for name, default in PROFILES[profile].items():
        value = getattr(args, name, None)
        value = default if value is None else float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'--{name} должен быть конечным положительным числом')
        setattr(args, name, value)
    return args


def profile_parameters(args):
    args = apply_profile(args)
    return {'profile': args.profile, **{name: getattr(args, name) for name in PROFILES['standard']}}


def parameters_from_settings(settings):
    """Read saved CLI settings; historical manifests retain the 10/12/20 defaults."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_profile_arguments(parser)
    args, _ = parser.parse_known_args(settings)
    return profile_parameters(args)
