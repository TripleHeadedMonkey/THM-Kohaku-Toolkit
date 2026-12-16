"""CPU-only bridge, Start/preflight, and trainer capability checks."""
from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from aitk_bridge import inspect_job
from engines.kohaku import KohakuMossEngine
from inspect_job import model_asset_check
from skins.contrast_schedule import CAPABILITY, OPTION, keyframes


def job(options=None, arch='moss_image:base'):
    return {'config': {'name': 'contrast_cpu_fixture', 'process': [{
        'model': {'arch': arch, 'name_or_path': 'weights.safetensors'},
        'network': {'type': 'lora', 'linear': 8, 'linear_alpha': 8},
        'training_folder': 'test_output',
        'datasets': [{'folder_path': 'synthetic_only', 'resolution': [256], 'caption_ext': 'txt'}],
        'train': {'batch_size': 1, 'steps': 5, 'gradient_accumulation': 1, 'train_unet': True,
                  'noise_scheduler': 'flowmatch', 'optimizer': 'adamw', 'timestep_type': 'linear',
                  'content_or_style': 'balanced', 'lr': 0.0001, 'dtype': 'bf16', 'disable_sampling': True},
        'save': {'save_every': 1, 'max_step_saves_to_keep': 2, 'save_format': 'comfy'},
        'kohaku_options': options or {},
    }]}}


def load_private_native():
    source = Path(os.environ['THM_TEST_CONTRAST_NATIVE_SOURCE']).resolve()
    spec = importlib.util.spec_from_file_location('thm_private_contrast_fixture', source)
    native = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: native}):
        spec.loader.exec_module(native)
    assert native.KEY == CAPABILITY
    knob_file = source.with_name('knobs.py')
    knob_source = knob_file.read_text()
    assert OPTION in knob_source
    return native


class ContrastBridgeTests(unittest.TestCase):
    options = {'POSITIVE_CONTRAST_ENABLED': True, OPTION: [[0, 1.5], [50, 1]]}

    def test_missing_or_empty_keeps_scalar_and_does_not_probe_trainer(self):
        for empty in ({}, {OPTION: []}, {OPTION: None}):
            with patch('skins.contrast_schedule.import_module') as probe:
                config = job({'POSITIVE_CONTRAST_ENABLED': True,'POSITIVE_CONTRAST': 1.7, **empty})
                plan = inspect_job(config)
                queue = model_asset_check(config)
                self.assertTrue(plan['ready'], plan['errors'])
                self.assertTrue(queue['ready'], queue)
                self.assertNotIn(OPTION, plan['draft'])
                self.assertEqual(plan['draft']['POSITIVE_CONTRAST'], 1.7)
                self.assertFalse(plan['compat']['strict_resume_recipe'])
                probe.assert_not_called()

    def test_legacy_trainer_rejected_by_inspect_start_and_engine(self):
        for old in (
            lambda name: (_ for _ in ()).throw(ModuleNotFoundError(name)),
            lambda name: NS(KEY=CAPABILITY, schedule_problems=lambda k: []) if name.endswith('contrast_schedule') else NS(KNOWN={'POSITIVE_CONTRAST'}),
        ):
            with patch('skins.contrast_schedule.import_module', side_effect=old):
                config = job(self.options)
                plan = inspect_job(config)
                a = model_asset_check(config)
                engine = KohakuMossEngine()
                self.assertFalse(plan['ready'])
                self.assertFalse(a['ready'])
                self.assertIn('current pinned trainer', ' '.join(plan['errors']))
                self.assertIn('current pinned trainer', ' '.join(a['errors']))
                self.assertNotIn(OPTION, plan['draft'])
                native = engine.preflight({'settings': self.options})
                self.assertFalse(native['ok'])
                self.assertIn('current pinned trainer', ' '.join(native['errors']))
                with self.assertRaisesRegex(ValueError, 'current pinned trainer'):
                    engine._execute({'settings': self.options})

    def test_rejects_malformed_keyframes_without_probing(self):
        invalid = (False, {}, [[1, 1]], [[0, True]], [[0, 1],[0, 2]], [[0, float('nan')]],
                   [[0, 12]], [[0, 1], [2.0, 2]], [[0]], [[0, 1], [2, -1]])
        for raw in invalid:
            with self.subTest(raw=raw), patch('skins.contrast_schedule.import_module') as probe:
                with self.assertRaises(ValueError):
                    keyframes(raw)
                plan = inspect_job(job({**self.options, OPTION: raw}))
                self.assertFalse(plan['ready'])
                self.assertTrue(plan['errors'])
                probe.assert_not_called()

    @unittest.skipUnless('THM_TEST_CONTRAST_NATIVE_SOURCE' in os.environ, 'private native draft not selected')
    def test_private_native_contract_passes_base_and_forces_strict_resume(self):
        native = load_private_native()
        def modules(name):
            return native if name.endswith('contrast_schedule') else NS(KNOWN={OPTION})
        with patch('skins.contrast_schedule.import_module', side_effect=modules):
            config = job(self.options)
            plan = inspect_job(config)
            self.assertTrue(plan['ready'], plan['errors'])
            self.assertEqual(plan['draft'][OPTION],[[0,1.5],[50,1.0]])
            self.assertEqual(plan['draft']['VARIANT'],'base')
            self.assertTrue(plan['compat']['strict_resume_recipe'])
            self.assertTrue(model_asset_check(config)['ready'])
            config['config']['process'][0]['kohaku_options']['STRICT_RESUME_RECIPE'] = False
            self.assertTrue(inspect_job(config)['compat']['strict_resume_recipe'])

    @unittest.skipUnless('THM_TEST_CONTRAST_NATIVE_SOURCE' in os.environ, 'private native draft not selected')
    def test_engine_preflight_uses_native_default_only_when_devices_absent(self):
        native = load_private_native()
        engine = KohakuMossEngine()
        def modules(name):
            return native if name.endswith('contrast_schedule') else NS(KNOWN={OPTION})
        with patch('skins.contrast_schedule.import_module', side_effect=modules), \
             patch.object(engine, 'caption_policy_problems', return_value=[]), \
             patch.object(engine, 'validation_scope', side_effect=lambda compat: nullcontext()), \
             patch.object(engine, 'validate', return_value={'ok': True, 'errors': []}) as validate:
            plan = inspect_job(job(self.options))
            self.assertTrue(plan['ready'], plan['errors'])
            raw = plan['draft']
            self.assertNotIn('DEVICES', raw)  # isolated_profile_acceptance's exact request
            self.assertTrue(engine.preflight({'settings': raw, 'compat': plan['compat']})['ok'])
            self.assertNotIn('DEVICES', raw)
            validate.assert_called_once()
            validate.reset_mock()
            for devices in ([], None, [0, 1]):
                with self.subTest(devices=devices):
                    result = engine.preflight({'settings': {**raw, 'DEVICES': devices}, 'compat': plan['compat']})
                    self.assertFalse(result['ok'])
                    self.assertIn('single-device', ' '.join(result['errors']))
                    validate.assert_not_called()
            self.assertTrue(engine.preflight({'settings': {**raw, 'DEVICES': [1]}, 'compat': plan['compat']})['ok'])
            validate.assert_called_once()

    @unittest.skipUnless('THM_TEST_CONTRAST_NATIVE_SOURCE' in os.environ, 'private native draft not selected')
    def test_private_native_contract_rejects_unsupported_profiles(self):
        native = load_private_native()
        def modules(name):
            return native if name.endswith('contrast_schedule') else NS(KNOWN={OPTION})
        with patch('skins.contrast_schedule.import_module', side_effect=modules):
            for arch, more, edit_field in (
                ('moss_image', {}, None), ('moss_image:base_edit', {}, None),
                ('moss_image:base', {'EDIT_TRAINING': True}, None),
                ('moss_image:base', {'SDA_ENABLED': True}, None),
                ('moss_image:base', {'BLANK_PRESERVE_WEIGHT': .1}, None),
                ('moss_image:base', {'CAPTION_PRIORITY_SCHEDULE': [[0,{'full': 1}]]}, None),
                ('moss_image:base', {'POSITIVE_CONTRAST_ENABLED': False}, None),
                ('moss_image:base', {}, ('train', 'optimizer', 'prodigy')),
                ('moss_image:base', {}, ('model', 'compile', True)),
            ):
                with self.subTest(arch=arch, more=more, edit_field=edit_field):
                    config = job({**self.options, **more}, arch)
                    if edit_field:
                        group, key, value = edit_field
                        config['config']['process'][0][group][key] = value
                    plan = inspect_job(config)
                    self.assertFalse(plan['ready'])
                    self.assertNotIn(OPTION, plan['draft'])
                    self.assertTrue(any('contrast schedule' in e.lower() or OPTION in e for e in plan['errors']),
                                    plan['errors'])


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ContrastBridgeTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise AssertionError('Contrast bridge regression')


if __name__ == '__main__':
    main()
