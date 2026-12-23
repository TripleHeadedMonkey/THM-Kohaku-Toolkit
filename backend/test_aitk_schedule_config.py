from unittest import TestCase, TextTestRunner, defaultTestLoader

from skins.aitk_schedule_config import schedule_settings


class ScheduleSettingsTests(TestCase):
    def test_shared_fallbacks_preserve_legacy_schedule(self):
        cases = (
            ({}, ('constant', 0, {})),
            ({'lr_scheduler': 'constant_with_warmup'}, ('constant', 1000, {'end': 1001})),
            ({'lr_scheduler': 'cosine'}, ('aitk_cosine', 0, {'end': 30, 'eta_factor': 0.0})),
            ({'lr_scheduler': 'linear'}, ('aitk_linear', 0, {'start_factor': 1/3, 'end_factor': 1.0, 'end': 30})),
            ({'lr_scheduler': 'step', 'lr_scheduler_params': {'step_size': 4}},
             ('step', 0, {'step_size': 4, 'gamma': 0.1, 'end': 30})),
        )
        for fields, expected in cases:
            with self.subTest(fields=fields):
                problems = []
                self.assertEqual(schedule_settings({'steps': 30, **fields}, .001, problems), expected)
                self.assertEqual(problems, [])

    def test_options_override_fallbacks_without_changing_input(self):
        options = {'T_0': 6, 'T_mult': 2, 'eta_min': .0005}
        problems = []
        self.assertEqual(
            schedule_settings({'steps': 30, 'lr_scheduler': 'cosine_with_restarts',
                               'lr_scheduler_params': options}, .001, problems),
            ('aitk_cosine_restarts', 0, {'first_cycle': 6, 'cycle_mult': 2, 'eta_factor': .5}),
        )
        self.assertEqual(problems, [])
        self.assertEqual(options, {'T_0': 6, 'T_mult': 2, 'eta_min': .0005})


def main():
    if not TextTestRunner().run(defaultTestLoader.loadTestsFromTestCase(ScheduleSettingsTests)).wasSuccessful():
        raise AssertionError('Schedule settings regression')


if __name__ == '__main__':
    main()
