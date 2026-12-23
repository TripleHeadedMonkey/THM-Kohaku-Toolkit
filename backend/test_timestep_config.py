"""CPU-only checks for the timestep feature contract."""
import unittest

from skins.timestep_config import timestep_settings


class TimestepSettingsTests(unittest.TestCase):
    def test_simple_and_grid_have_distinct_native_keys(self):
        train = {"timestep_type": "linear", "content_or_style": "balanced"}
        problems = []
        self.assertEqual(
            timestep_settings(train, problems),
            {"TIMESTEP": "aitk_linear", "TIMESTEP_KWARGS": {"content_or_style": "balanced"}},
        )
        grid = timestep_settings(train | {"min_noise_steps": 7, "max_noise_steps": 30}, problems)
        self.assertEqual(grid["TIMESTEP"], "aitk_training_grid")
        self.assertEqual(grid["TIMESTEP_KWARGS"]["min_index"], 7)
        self.assertEqual(grid["TIMESTEP_KWARGS"]["max_index"], 30)
        self.assertFalse(problems)

    def test_loss_weighting_is_a_separate_result(self):
        problems = []
        out = timestep_settings({"timestep_type": "weighted", "content_or_style": "style"}, problems)
        self.assertEqual(out["TIMESTEP"], "aitk_linear")
        self.assertEqual(out["WEIGHTING"], "aitk_bell")
        self.assertFalse(problems)

    def test_invalid_sampler_does_not_emit_fallback_settings(self):
        for args in ({"timestep_type": "unknown"}, {"timestep_shift": float("nan")},
                     {"timestep_type": "next_sample", "max_noise_steps": 100}):
            with self.subTest(args=args):
                problems = ["unrelated setting is invalid"]
                train = {"timestep_type": "linear", "content_or_style": "balanced"} | args
                self.assertEqual(timestep_settings(train, problems), {})
                self.assertEqual(problems[0], "unrelated setting is invalid")
                self.assertGreater(len(problems), 1)


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TimestepSettingsTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise AssertionError("Timestep settings regression")


if __name__ == "__main__":
    main()
