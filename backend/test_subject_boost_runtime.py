"""CPU tests for the explicit Subject Boost wrapper and its portable fixture."""
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from subject_boost_runtime import (
    FORMAT, _regional_loss, load_subject_boost_manifest, subject_boost_context,
    validate_subject_boost_config,
)


class SubjectBoostTests(unittest.TestCase):
    def setUp(self):
        # Keep fixtures in this checkout, not in Windows TEMP on the system disk.
        self.tmp = tempfile.TemporaryDirectory(
            prefix="subject-test-", dir=Path(__file__).resolve().parent.parent)
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.data = root / "data"
        self.masks = root / "masks"
        self.data.mkdir()
        self.masks.mkdir()
        self.manifest = root / "manifest.json"
        for name in ("a.png", "b.png"):
            Image.new("RGB", (8, 8)).save(self.data / name)
        mask = Image.new("L", (8, 8))
        mask.paste(255, (0, 0, 4, 8))
        self.mask = self.masks / "a.png"
        mask.save(self.mask)
        self.caption = self.data / "a.txt"
        self.caption.write_text("Mode: ink\nSubjects: A Mi-Go stands near a rock\n"
                                "Prompt: A winged creature\n", encoding="utf-8")
        self.record = {"format": FORMAT, "images": {
            "a.png": {"image_sha256": self.hash(self.data / "a.png"),
                      "caption_sha256": self.hash(self.caption),
                      "regions": [{"name": "Mi-Go", "caption": "Mi-Go", "mask": "masks/a.png",
                                   "sha256": self.hash(self.mask)}]},
            "b.png": {"image_sha256": self.hash(self.data / "b.png"),
                      "caption_sha256": None, "regions": []}}}
        self.save()
        self.config = {"DATASETS": [{"source": "folder", "path": str(self.data)}]}

    @staticmethod
    def hash(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def save(self):
        self.manifest.write_text(json.dumps(self.record), encoding="utf-8")

    def load(self):
        return load_subject_boost_manifest(self.manifest, self.data)

    def test_named_and_unnamed(self):
        rows, fingerprint = self.load()
        self.assertEqual(rows["a.png"][0].caption, "Mi-Go")
        self.assertEqual(rows["a.png"][0].mask, self.mask)
        self.assertEqual(rows["b.png"], ())
        self.assertEqual(fingerprint, self.hash(self.manifest))

    def test_name_not_in_subject_field_rejected(self):
        self.caption.write_text("Subjects: An unnamed monster\nPrompt: Mi-Go\n", encoding="utf-8")
        self.record["images"]["a.png"]["caption_sha256"] = self.hash(self.caption)
        self.save()
        with self.assertRaisesRegex(ValueError, "Unverified"):
            self.load()

    def test_name_tokens_cannot_match_embedded_multitoken(self):
        self.caption.write_text("Subjects: Anti-Mi-Go\n", encoding="utf-8")
        self.record["images"]["a.png"]["caption_sha256"] = self.hash(self.caption)
        self.save()
        with self.assertRaisesRegex(ValueError, "Unverified"):
            self.load()

    def test_explicit_tag_allowed_and_non_subject_caption_rejected(self):
        self.caption.write_text("/@Mi-Go/", encoding="utf-8")
        self.record["images"]["a.png"]["caption_sha256"] = self.hash(self.caption)
        self.record["images"]["a.png"]["regions"][0]["caption"] = "/@Mi-Go/"
        self.save()
        self.assertEqual(self.load()[0]["a.png"][0].caption, "/@Mi-Go/")
        self.record["images"]["a.png"]["regions"][0]["caption"] = "Mi-Go, in a forest"
        self.save()
        with self.assertRaisesRegex(ValueError, "Unverified"):
            self.load()

    def test_reviewed_name_only_slug_is_authoritative_and_hashed(self):
        self.caption.write_text("Mode: ink\nSubjects: A sealed vessel\n", encoding="utf-8")
        names = self.data / "a.name.txt"
        names.write_text("/@rhan_tegoth/; /@mi_go/", encoding="utf-8")
        row = self.record["images"]["a.png"]
        row["caption_sha256"] = self.hash(self.caption)
        row["name_caption_sha256"] = self.hash(names)
        row["regions"][0].update(name="Rhan-Tegoth", caption="/@rhan_tegoth/")
        self.save()
        self.assertEqual(self.load()[0]["a.png"][0].name, "Rhan-Tegoth")
        names.write_text("/@mi_go/", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.load()
        row["name_caption_sha256"] = self.hash(names)
        self.save()
        with self.assertRaisesRegex(ValueError, "Unverified"):
            self.load()
        names.write_text("Not a name-only caption /@rhan_tegoth/", encoding="utf-8")
        row["name_caption_sha256"] = self.hash(names)
        self.save()
        with self.assertRaisesRegex(ValueError, "only standalone"):
            self.load()

    def test_changed_file_detected(self):
        with self.mask.open("ab") as handle:
            handle.write(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.load()

    def test_mask_escape_detected(self):
        self.record["images"]["a.png"]["regions"][0]["mask"] = "masks/../a.png"
        self.save()
        with self.assertRaisesRegex(ValueError, "relative path"):
            self.load()

    def test_mismatched_dimensions_rejected_even_with_matching_digest(self):
        Image.new("L", (9, 9), 255).save(self.mask)
        self.record["images"]["a.png"]["regions"][0]["sha256"] = self.hash(self.mask)
        self.save()
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.load()

    def test_knob_compatibility(self):
        validate_subject_boost_config(self.config, self.data)
        for bad in ({"NUM_WORKERS": 1}, {"ALGO": "full"}, {"VARIANT": "edit"}, {"ELEMENT_BOOST": True},
                    {"OPTIMIZER_KWARGS": {"in_backward": True}},
                    {"DEVICES": [0, 1]}, {"TEXT_CACHE": "offline"}, {"PARALLEL": "ddp"}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "requires"):
                validate_subject_boost_config(self.config | bad, self.data)

    def test_only_verified_loha_profile_is_allowed(self):
        profile = self.config | {"ALGO": "loha", "OPTIMIZER": "automagic3",
                                 "OPTIMIZER_KWARGS": {"fused": False}}
        validate_subject_boost_config(profile, self.data)
        for cfg in (profile | {"BATCH_SIZE": 2}, profile | {"OPTIMIZER": "adamw"},
                    profile | {"OPTIMIZER_KWARGS": {"fused": True}}):
            with self.assertRaisesRegex(ValueError, "requires"):
                validate_subject_boost_config(cfg, self.data)

    def test_region_loss_has_no_outside_gradient(self):
        pred = torch.tensor([[1., 3.], [5., 7.], [9., 11.]], requires_grad=True)
        loss = _regional_loss(pred, torch.zeros_like(pred), torch.tensor([1., 0., 1.]),
                              torch.tensor([2.]), 0.25)
        self.assertAlmostEqual(loss.item(), (5 + 101) * .25)
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.tensor([[.25, .75], [0., 0.], [2.25, 2.75]]))
        with self.assertRaisesRegex(ValueError, "token layout"):
            _regional_loss(pred, pred, torch.ones(2), torch.ones(1), 1)

    def test_native_crop_flip_and_token_subsetting(self):
        from kohakumoss.training import entry
        from kohakumoss_data.dataset import MossDataset
        import kohakumoss_data.region_weights as regions

        item = SimpleNamespace(row_id=0, crop_ltrb=(0, 0, 8, 8), target_hw=(8, 8), flip=True)
        dataset = SimpleNamespace(planner=SimpleNamespace(
            plan=lambda *_: SimpleNamespace(items=[item])),
            catalog=[SimpleNamespace(locator="a.png", w=8, h=8)])
        host_batch = SimpleNamespace(ids=torch.tensor([0]), text_drop=[False],
                                     img_keep=[torch.tensor([1, 2, 3])], hw=[(2, 2)])
        with patch.object(MossDataset, "materialize", return_value=host_batch), \
                patch.object(entry, "run", return_value="native job"), \
                patch.object(regions, "load_region", wraps=regions.load_region) as native_region:
            with subject_boost_context(self.manifest, self.data):
                self.assertEqual(entry.run(self.config), "native job")
                result = MossDataset.materialize(dataset, 0)
                native_region.assert_called_once_with(self.mask, (8, 8), (0, 0, 8, 8),
                                                       (8, 8), (2, 2), True)
                self.assertEqual(len(result._thm_subject_views), 1)
                self.assertEqual(result._thm_subject_views[0][0], "Mi-Go")
                # Right side is active after flip. Token [0] was cropped from the token list.
                self.assertGreater(result._thm_subject_views[0][1][0].item(), 0.75)
                self.assertEqual(result._thm_subject_views[0][1][1].item(), 0)
                self.assertGreater(result._thm_subject_views[0][1][2].item(), 0.75)
                dataset.catalog[0].locator = "b.png"
                result = MossDataset.materialize(dataset, 0)
                self.assertEqual(result._thm_subject_views, [])
                Image.new("RGB", (8, 8)).save(self.data / "unlisted.png")
                with self.assertRaisesRegex(ValueError, "does not match"):
                    entry.run(self.config)

    def test_frozen_regional_text_and_native_packed_sequence(self):
        from kohakumoss.training import entry
        from kohakumoss.training.step import DeviceBatcher

        observations = []
        def encode(prompts):
            observations.append((prompts, torch.is_grad_enabled()))
            return [torch.ones(3, 6, requires_grad=True)]

        fake = SimpleNamespace(device=torch.device("cpu"), rope_axes=4)
        built = SimpleNamespace(text_encoder=SimpleNamespace(encode=encode))
        host_batch = SimpleNamespace(
            hw=torch.tensor([[2, 2]]), img_keep=[torch.tensor([0, 2, 3])],
            text_limit=[2], _thm_subject_views=[("Mi-Go", torch.tensor([1., 0., 1.]))],
        )
        with patch.object(entry, "build_batcher", return_value=fake), \
                patch.object(DeviceBatcher, "__call__", side_effect=lambda *_: SimpleNamespace()):
            with subject_boost_context(self.manifest, self.data):
                worker = entry.build_batcher(self.config, built, "cpu")
                result = DeviceBatcher.__call__(worker, host_batch)
                text, seq, mask = result._thm_subject_views[0]
                self.assertEqual(observations, [(["Mi-Go"], False)])
                self.assertFalse(text.requires_grad)
                self.assertEqual(tuple(text.shape), (2, 6))
                self.assertEqual(seq.seg_img.numel(), 3)
                self.assertEqual(seq.seg_txt.numel(), 2)
                torch.testing.assert_close(mask, torch.tensor([1., 0., 1.]))
                DeviceBatcher.__call__(worker, host_batch)
                self.assertEqual(len(observations), 1)

    def test_priority_kept_and_same_prepared_noise_target_reused(self):
        from kohakumoss.training import entry
        from kohakumoss.training.step import TrainStep

        @dataclass
        class Prepared:
            text: object
            seq: object
            sigma: object
            noisy: object
            target: object
            weight: object

        x = torch.tensor([[2.], [9.]], requires_grad=True)
        prepared = Prepared("full", "orig", object(), object(), torch.zeros_like(x), torch.ones(1))
        state = SimpleNamespace(autocast=nullcontext, positive_contrast_enabled=False,
                                hard_weight=1., pre_forward=lambda sigma, seq, i: None)
        seen = []
        state._predict = lambda p: seen.append(p) or x
        state.prepare = lambda *args: TrainStep.prepare(state, *args)
        result = object()
        db = SimpleNamespace(_thm_subject_views=[("Mi-Go", "new", torch.tensor([1., 0.]))])

        def original_step(self, batch, denom, i):
            self.prepare(batch, i)
            return result

        with patch.object(TrainStep, "__call__", original_step), \
                patch.object(TrainStep, "prepare", return_value=prepared), \
                patch.object(TrainStep, "priority_losses", return_value=[("existing", 7)]), \
                patch.object(TrainStep, "contrast_recipe", return_value={"existing": 8}):
            saved = entry.run
            with subject_boost_context(self.manifest, self.data):
                self.assertIs(TrainStep.__call__(state, db, torch.ones(1), 3), result)
                losses = list(TrainStep.priority_losses(state))
                self.assertEqual(losses[0], ("existing", 7))
                self.assertEqual(losses[1][0], "subject_boost_1")
                losses[1][1].backward()
                torch.testing.assert_close(x.grad, torch.tensor([[1.], [0.]]))
                regional, = seen
                self.assertIs(regional.noisy, prepared.noisy)
                self.assertIs(regional.target, prepared.target)
                self.assertIs(regional.sigma, prepared.sigma)
                self.assertEqual((regional.text, regional.seq), ("Mi-Go", "new"))
                identity = TrainStep.contrast_recipe(state)
                self.assertEqual(identity["existing"], 8)
                self.assertEqual(identity["named_subject_boost"]["manifest_sha256"],
                                 self.hash(self.manifest))
                self.assertEqual(list(TrainStep.priority_losses(state)), [("existing", 7)])
            self.assertIs(entry.run, saved)

    def test_context_restores_on_exception_and_disallows_overlap(self):
        from kohakumoss.training import entry
        original = entry.run
        with self.assertRaisesRegex(RuntimeError, "application failure"):
            with subject_boost_context(self.manifest, self.data):
                self.assertIsNot(entry.run, original)
                with self.assertRaisesRegex(RuntimeError, "cannot overlap"):
                    with subject_boost_context(self.manifest, self.data):
                        self.fail("nested context unexpectedly activated")
                raise RuntimeError("application failure")
        self.assertIs(entry.run, original)


if __name__ == "__main__":
    unittest.main()
