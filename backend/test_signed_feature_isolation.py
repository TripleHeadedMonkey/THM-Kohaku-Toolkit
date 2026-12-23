"""Independent caption routes for scheduled training."""
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from run_signed_subject_boost import call_caption_route
from scheduled_features import UpdateCounts, update_counts, update_options


class CaptionRouteTests(unittest.TestCase):
    def test_name_only_bypasses_priority_only_on_its_own_update(self):
        original = object()
        seen = []
        stepper = SimpleNamespace(caption_priority=original)

        def native_call(train_step, batch, denom, step):
            seen.append((step, train_step.caption_priority))
            return batch

        for update, name_only in enumerate((False, True, False)):
            self.assertEqual(
                call_caption_route(native_call, stepper, update, None, update, name_only=name_only),
                update,
            )
        self.assertEqual(seen, [(0, original), (1, None), (2, original)])

    def test_name_only_restores_priority_on_exception(self):
        state = SimpleNamespace(caption_priority=object())
        original = state.caption_priority

        def fail(*args):
            raise RuntimeError('step failed')

        with self.assertRaisesRegex(RuntimeError, 'step failed'):
            call_caption_route(fail, state, None, None, 0, name_only=True)
        self.assertIs(state.caption_priority, original)


class ScheduledPreflightTests(unittest.TestCase):
    def test_static_noise_is_not_a_name_only_dependency(self):
        from run_signed_subject_boost import preflight
        config = {"STEPS": 1, "INIT_FROM": "", "STATIC_NOISE_FILE": "existing.safetensors"}
        bank = {"img": {"name": "/@yig/"}}
        slot = {"update": 1, "stem": "img", "name_only": True, "signed_negative": False}
        with patch("kohakumoss.training.knobs.check", return_value=config):
            preflight(config, bank, [slot])
            with self.assertRaisesRegex(ValueError, "matched per-update noise"):
                preflight(config, bank, [slot | {"signed_negative": True}])


class FeatureOptionsTests(unittest.TestCase):
    def test_presets_are_independent_but_compose_to_the_tested_counts(self):
        signed = {"enabled": True}
        names = {"enabled": True}
        self.assertEqual(update_options(), {})
        self.assertEqual(update_counts(update_options(signed), 300), UpdateCounts(30, 0, 0))
        self.assertEqual(update_counts(update_options(names=names), 300), UpdateCounts(0, 28, 0))
        options = update_options(signed, names)
        self.assertEqual(update_counts(options, 300), UpdateCounts(30, 28, 3))
        self.assertEqual(options["signed_loss"]["coefficient"], -0.5)
        self.assertEqual(signed, {"enabled": True})
        self.assertEqual(names, {"enabled": True})

    def test_bad_overlap_fails_without_turning_on_another_feature(self):
        signed = {"enabled": True}
        names = {"enabled": True, "update_fraction": 0.01, "signed_overlap_fraction": 1}
        with self.assertRaisesRegex(ValueError, "do not fit"):
            update_counts(update_options(signed, names), 300)
        self.assertEqual(update_counts(update_options(names=names), 300), UpdateCounts(0, 3, 0))


class ScheduledWorkerTests(unittest.TestCase):
    def test_worker_only_prepares_the_assets_selected_by_the_job(self):
        from scheduled_job import run_job
        from run_signed_subject_boost import read

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            dataset.mkdir()
            img = dataset / "test.png"
            img.write_bytes(b"not decoded in an input routing test")
            img.with_suffix(".txt").write_text("A creature in moonlight.", encoding="utf-8")
            img.with_suffix(".name.txt").write_text("/@yig/", encoding="utf-8")

            for feature, selected in (
                ("name", update_options(names={"enabled": True})),
                ("signed", update_options(signed={"enabled": True})),
            ):
                config = {"DATASETS": [{"source": "folder", "path": str(dataset)}],
                          "OUTPUT_DIR": str(root / "runs"), "RUN_NAME": feature, "STEPS": 3,
                          "SAMPLE_STEPS": 4, "SAMPLE_NEGATIVE": "preview only"}
                progress = SimpleNamespace(update=lambda **_: None, flags=lambda: (False, False))
                with (patch("kohakumoss.training.knobs.check", side_effect=lambda cfg: cfg),
                      patch("plan_signed_subject_boost.train_order", return_value=["test"] * 3),
                      patch("scheduled_job.preflight"),
                      patch("scheduled_job.execute") as run):
                    run_job(config, selected, progress)
                opts = run.call_args.args[0]
                self.assertIsNone(opts.mask_manifest)
                self.assertEqual(bool(opts.prepare_targets), feature == "signed")
                if feature == "signed":
                    preview = read(opts.config)
                    generation = read(opts.render_config)
                    self.assertEqual(preview["SAMPLE_STEPS"], 4)
                    self.assertEqual(generation["SAMPLE_STEPS"], 30)
                    self.assertEqual(generation["SAMPLE_NEGATIVE"], "")
                else:
                    self.assertIsNone(opts.render_config)
                routes = read(opts.plan)
                self.assertEqual(sum(r["name_only"] for r in routes), int(feature == "name"))
                self.assertEqual(sum(r["signed_negative"] for r in routes), int(feature == "signed"))

    def test_existing_checkpoint_cannot_be_overwritten_by_a_fresh_launch(self):
        from run_signed_subject_boost import guard_run_directory

        with TemporaryDirectory() as tmp:
            run = Path(tmp) / "job"
            checkpoint = run / "checkpoints" / "step_00000001"
            checkpoint.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "already has training output"):
                guard_run_directory(run, None, claimed_job=True)
            guard_run_directory(run, checkpoint, claimed_job=True)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                guard_run_directory(run, checkpoint)


class ComposedUITranslationTests(unittest.TestCase):
    def test_300_update_loha_presets_translate_together_without_hidden_fields(self):
        from aitk_bridge import inspect_job
        from test_contrast_schedule_bridge import job

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            draft = job({
                "CAPTION_PRIORITY_SCHEDULE": [[0, {"full": 2, "condensed": 1, "tags": 2}]],
                "POSITIVE_CONTRAST_ENABLED": True, "POSITIVE_CONTRAST": 1.25,
                "POSITIVE_CONTRAST_SCHEDULE": [[0, 1.25], [89, 1]],
                "POSITIVE_CONTRAST_BLEND": .25, "POSITIVE_CONTRAST_BLEND_LEFT": .15,
                "POSITIVE_CONTRAST_BLEND_RIGHT": .35, "BLANK_PRESERVE_WEIGHT": 1.0,
                "TEACHER": "weights",
            })
            process = draft["config"]["process"][0]
            process["train"].update(optimizer="automagic3", optimizer_params={"fused": False, "eps": 1e-30},
                                    steps=300, lr=6.7e-5)
            process["network"].update(type="loha", linear=32, linear_alpha=32)
            process["datasets"][0].update(resolution=[768], kohaku_subject_boost=True,
                                          folder_path=str(root/"dataset"))
            process.update(kohaku_signed_loss={"enabled": True}, kohaku_name_only={"enabled": True},
                           kohaku_caption_cuts_folder=str(root/"captions"))
            mapped = inspect_job(draft)
            self.assertTrue(mapped["ready"], mapped["errors"])
            self.assertEqual(update_counts(mapped["compat"]["scheduled_updates"], 300), UpdateCounts(30, 28, 3))
            self.assertEqual(mapped["compat"]["subject_boost"]["strength"], .25)
            self.assertEqual(mapped["draft"]["POSITIVE_CONTRAST_SCHEDULE"], [[0, 1.25], [89, 1]])
            self.assertTrue(mapped["compat"]["strict_resume_recipe"])
            self.assertIn("reviewed_caption_cuts", mapped["compat"])


class RendererRegistryTests(unittest.TestCase):
    def test_frozen_renderer_registers_the_queue_selected_timestep(self):
        from engines.kohaku import register_compatibility
        from kohakumoss.diffusion.timestep import TIMESTEPS
        register_compatibility()
        self.assertIn("aitk_linear", TIMESTEPS.names())


class SharedPresetTests(unittest.TestCase):
    def test_worker_defaults_and_returned_presets_are_independent(self):
        from feature_presets import tested_preset
        from inspect import signature
        from prepare_signed_targets import render_bank
        from run_signed_subject_boost import run
        from subject_boost_runtime import subject_boost_context

        signed = tested_preset("signed_loss")
        strength = tested_preset("subject_boost")["strength"]
        self.assertEqual(signature(run).parameters["coefficient"].default, signed["coefficient"])
        self.assertEqual(signature(render_bank).parameters["coefficient"].default, signed["coefficient"])
        self.assertEqual(signature(run).parameters["mask_strength"].default, strength)
        self.assertEqual(signature(subject_boost_context).parameters["strength"].default, strength)
        signed["target_skip_layers"].append(99)
        self.assertNotIn(99, tested_preset("signed_loss")["target_skip_layers"])

    def test_deliberate_overlap_uses_name_only_for_the_frozen_target(self):
        from plan_signed_subject_boost import build_slots
        from run_signed_subject_boost import expected_slots

        bank = {"img": {"master": "A creature in moonlight.", "name": "/@yig/"}}
        slots = build_slots(["img"] * 3, bank, names=1, signed=1, overlap=1, seed=0)
        _, target = next(iter(expected_slots(bank, slots).items()))
        self.assertEqual((target.kind, target.caption), ("name", "/@yig/"))


class HostStoragePolicyTests(unittest.TestCase):
    def test_host_can_raise_reserves_but_jobs_cannot_lower_the_safety_floor(self):
        from engines.storage_policy import require_free_space, reserve_gib

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = root / "host.json"
            self.assertEqual(reserve_gib("scheduled_training", settings_file=settings), 20)
            settings.write_text('{"storage_reserve_gib":{"scheduled_training":24}}', encoding="utf-8")
            self.assertEqual(reserve_gib("scheduled_training", settings_file=settings), 24)
            self.assertEqual(reserve_gib("signed_target_workspace", settings_file=settings), 10)
            with patch("engines.storage_policy.disk_usage", return_value=SimpleNamespace(free=23*2**30)):
                with self.assertRaisesRegex(ValueError, "24 GiB"):
                    require_free_space(root, "scheduled_training", settings_file=settings)
            settings.write_text('{"storage_reserve_gib":{"scheduled_training":1}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "20 GiB"):
                reserve_gib("scheduled_training", settings_file=settings)


class ReviewedCutsTests(unittest.TestCase):
    def test_reviewed_cuts_work_without_signed_or_name_only(self):
        from caption_cuts import fingerprint, load, policy, use_cuts
        from kohakumoss_data.dataset import MossDataset

        with TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "images"
            bank_path = Path(tmp) / "captions"
            dataset.mkdir()
            bank_path.mkdir()
            (dataset / "img.png").touch()
            (dataset / "img.txt").write_text("A monster in a cave.", encoding="utf-8")
            row = {"master": "A monster in a cave.", "action_pose": "striding",
                   "scene": "inside a cave", "form_texture": "leathery scales", "mode": "drawing"}
            import json
            (bank_path / "img.json").write_text(json.dumps(row), encoding="utf-8")
            conf = {"DATASETS": [{"path": str(dataset), "source": "folder"}],
                    "CAPTION_PRIORITY_SCHEDULE": [[0, {"full": 2, "condensed": 1, "tags": 2}]]}
            selected = policy(str(bank_path), conf, base=True)
            bank = load(selected)
            self.assertEqual(len(fingerprint(bank)), 64)
            dataset_mock = SimpleNamespace(cfg=SimpleNamespace(grad_acc=1),
                                           catalog=[SimpleNamespace(locator=str(dataset/"img.png"))],
                                           priority_variants=lambda *_: {})
            old = dataset_mock.priority_variants
            fake_materialize = lambda ds, *_: ds.priority_variants(0)
            with patch.object(MossDataset, "materialize", fake_materialize):
                with use_cuts(bank):
                    self.assertEqual(MossDataset.materialize(dataset_mock, 0)["condensed"], "striding")
                    self.assertEqual(MossDataset.materialize(dataset_mock, 1)["condensed"], "inside a cave")
                self.assertIs(MossDataset.materialize, fake_materialize)
            self.assertIs(dataset_mock.priority_variants, old)
            (dataset / "img.txt").write_text("Different caption.", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "do not match"):
                load(selected)


if __name__ == '__main__':
    unittest.main()
