"""Hole presets preserve existing defaults and expose reproducible experiments."""
import argparse
import contextlib
import inspect
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow_holes import HoleDetector
from hole_sensitivity import add_hole_arguments, hole_parameters, sensitivity_parameters
from flow_profiles import add_profile_arguments


def parsed(*options):
    parser = argparse.ArgumentParser()
    add_hole_arguments(parser)
    return parser.parse_args(options)


class HoleSensitivityTests(unittest.TestCase):
    def test_short_profile_selects_sensitive_and_records_actual_selection(self):
        parser = argparse.ArgumentParser()
        add_profile_arguments(parser)
        add_hole_arguments(parser)
        args = parser.parse_args(['--profile', 'short_accidents'])
        self.assertEqual(sensitivity_parameters(args)['hole_sensitivity'], 'sensitive')
        self.assertEqual(hole_parameters(args)['min_passes'], 1)

    def test_explicit_standard_overrides_short_profile_in_either_order(self):
        parser = argparse.ArgumentParser()
        add_profile_arguments(parser)
        add_hole_arguments(parser)
        for flags in (['--profile', 'short_accidents', '--hole_sensitivity', 'standard'],
                      ['--hole_sensitivity', 'standard', '--profile', 'short_accidents']):
            with self.subTest(flags=flags):
                self.assertEqual(sensitivity_parameters(parser.parse_args(flags))['hole_sensitivity'], 'standard')

    def test_standard_matches_detector_defaults(self):
        actual = hole_parameters(parsed())
        signature = inspect.signature(HoleDetector)
        self.assertEqual(actual, {
            name: signature.parameters[name].default for name in actual
        })
        self.assertEqual(set(actual), {
            'min_passes', 'ring_ratio', 'max_part_frac', 'confirm_s', 'idle_min_s',
            'gap_k', 'arr_min', 'min_cells', 'edge_px',
        })

    def test_relaxed_changes_only_four_thresholds(self):
        standard = hole_parameters(parsed())
        relaxed = hole_parameters(parsed('--hole_sensitivity', 'relaxed'))
        changes = {name: value for name, value in relaxed.items() if value != standard[name]}
        self.assertEqual(changes, {
            'min_passes': 2, 'ring_ratio': 0.2, 'max_part_frac': 0.25, 'confirm_s': 1.5,
        })

    def test_sensitive_parameters_are_known_valid_detector_arguments(self):
        parameters = hole_parameters(parsed('--hole_sensitivity', 'sensitive'))
        self.assertEqual(parameters, {
            'min_passes': 1, 'ring_ratio': 0.1, 'max_part_frac': 0.5, 'confirm_s': 1.0,
            'idle_min_s': 2.0, 'gap_k': 1.5, 'arr_min': 0.5, 'min_cells': 1, 'edge_px': 12,
        })
        inspect.signature(HoleDetector).bind(fps=10, labels=None, **parameters)
        for name, value in parameters.items():
            with self.subTest(parameter=name):
                self.assertGreater(value, 0)
                if name in ('ring_ratio', 'max_part_frac'):
                    self.assertLessEqual(value, 1)
                if name in ('min_passes', 'min_cells', 'edge_px'):
                    self.assertIsInstance(value, int)

    def test_cli_rejects_unknown_choices(self):
        for flag in ('--hole_sensitivity', '--repeat_handling'):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    parsed(flag, 'unknown')
            self.assertEqual(raised.exception.code, 2)

    def test_legacy_namespaces_use_standard_and_fresh_without_mutation(self):
        args = SimpleNamespace()
        self.assertEqual(sensitivity_parameters(args), {
            'hole_sensitivity': 'standard', 'repeat_handling': 'fresh',
            'hole_parameters': hole_parameters(parsed()),
        })
        self.assertEqual(vars(args), {})

    def test_returned_dictionaries_are_independent(self):
        args = parsed('--hole_sensitivity', 'relaxed')
        first = hole_parameters(args)
        second = sensitivity_parameters(args)
        first['min_passes'] = 100
        second['hole_parameters']['confirm_s'] = 100
        self.assertEqual(hole_parameters(args)['min_passes'], 2)
        self.assertEqual(hole_parameters(args)['confirm_s'], 1.5)
        self.assertEqual(second['hole_parameters']['min_passes'], 2)

    def test_selected_configuration_can_be_recorded_as_json(self):
        actual = sensitivity_parameters(parsed('--hole_sensitivity', 'sensitive',
                                               '--repeat_handling', 'legacy'))
        self.assertEqual(actual['hole_sensitivity'], 'sensitive')
        self.assertEqual(actual['repeat_handling'], 'legacy')
        self.assertEqual(json.loads(json.dumps(actual)), actual)

    def test_programmatic_invalid_choices_are_rejected(self):
        for args in (SimpleNamespace(hole_sensitivity='unknown'),
                     SimpleNamespace(repeat_handling='unknown')):
            with self.subTest(args=args), self.assertRaises(ValueError):
                sensitivity_parameters(args)


if __name__ == '__main__':
    unittest.main()
