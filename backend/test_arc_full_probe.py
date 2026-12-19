import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from aitk_job_store import CheckpointingProgress, JobStopped
from engines.accelerator_location import require_supported_xpu
from engines.arc_full_probe import apply_profile, validate_profile

class ArcFullSmokeTests(unittest.TestCase):
    def test_only_explicit_profile_passes_xpu_guard(self):
        settings = {"OUTPUT_DIR": ".", "RUN_NAME": "test"}
        apply_profile(settings)
        require_supported_xpu(settings, {"arc_xpu_full": True, "arc_xpu_full_probe": True})
        with self.assertRaisesRegex(ValueError, "Full Model"):
            require_supported_xpu(settings, {"full_base_adafactor": True})
        for change in ({"RESUME": "old"}, {"TARGET_AREA": 256**2}, {"SAVE_FORMAT": "comfy"},
                       {"TRAIN_ATTENTION_BACKEND": "preset"}, {"STEPS": 7}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_profile({**settings, **change})

    def test_experimental_settings_keep_user_choices(self):
        settings = {"OUTPUT_DIR": ".", "RUN_NAME": "test", "ALGO": "full", "PRECISION": "bf16",
                    "TARGET_AREA": 512**2, "STEPS": 28, "SAVE_FORMAT": "comfy",
                    "TRAIN_ATTENTION_BACKEND": "auto", "LR": 2e-5}
        apply_profile(settings, smoke=False)
        require_supported_xpu(settings, {"arc_xpu_full": True})
        self.assertEqual((settings["TARGET_AREA"], settings["STEPS"], settings["SAVE_FORMAT"],
                          settings["TRAIN_ATTENTION_BACKEND"], settings["LR"]),
                         (512**2, 28, "comfy", "auto", 2e-5))

    def test_experimental_stop_never_saves_or_requeues(self):
        store, checkpoints, parts = Mock(), Mock(), Mock()
        store.flags.return_value = (False, True)
        with self.assertRaises(JobStopped) as caught:
            CheckpointingProgress(store, checkpoints, parts, resumable=False).on_step_end(
                SimpleNamespace(step=1), None)
        self.assertIsNone(caught.exception.checkpoint)
        self.assertFalse(caught.exception.requeue)
        checkpoints.save.assert_not_called()
        parts.assert_not_called()

if __name__ == "__main__":
    unittest.main()
