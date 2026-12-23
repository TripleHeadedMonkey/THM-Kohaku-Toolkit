from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw
from ai_element_boost.subject_identity import grounded, identity_input, verified_names
from ai_element_boost_cache import digest
from prepare_subject_boost import FORMAT, MANIFEST, MODEL_KEYS, prepare, resolve_models


class SubjectIdentityTests(unittest.TestCase):
    def test_full_caption_and_delimiters(self):
        self.assertEqual(verified_names("Subjects: A red-winged Mi-Go miniature has a dark head.\nPrompt: Cthulhu"), ["Mi-Go"])
        self.assertEqual(verified_names("Subjects: Azathoth, a many-eyed creature.\nPrompt: elsewhere"), ["Azathoth"])
        self.assertEqual(verified_names("Subjects: A blue-green figure has thin limbs. There are blue wings.\nPrompt: Ithaqua."), [])
        self.assertEqual(verified_names("/@uzumaki_naruto/, /@sakura_haruno/"), ["uzumaki_naruto", "sakura_haruno"])

    def test_verified_sidecars_and_quotes(self):
        caption = "Subjects: An orange Yig miniature has curved wings.\nPrompt: Yig on a stand."
        self.assertEqual(identity_input(caption, "")[0], [])
        names, wording = identity_input(caption, "/@yig/")
        self.assertEqual(names, ["Yig"])
        self.assertEqual(grounded(names, "yig", "Yig miniature has curved wings", wording), "Yig")
        self.assertIsNone(grounded(names, "yig", "Yig is angry", wording))
        self.assertIsNone(grounded(["Uzumaki Naruto", "Sakura"], "Sakura", "Uzumaki Naruto and Sakura", "Uzumaki Naruto and Sakura stand."))
        with self.assertRaisesRegex(ValueError, "solely"):
            identity_input(caption, "/@yig/ and another figure")
        with self.assertRaisesRegex(ValueError, "not present"):
            identity_input(caption, "/@nyarlathotep/")


class SubjectPreparationTests(unittest.TestCase):
    def create_models(self, root):
        config = {}
        for key in MODEL_KEYS:
            suffix = ".safetensors" if key in {"editor_diffusion", "editor_encoder", "editor_vae"} else ""
            path = root / (key + suffix)
            if key == "comfy_root":
                path.mkdir()
            else:
                path.touch()
            config[key] = path.name
        path = root / "models.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path

    def create_data(self, root, rows):
        dataset = root / "dataset"
        dataset.mkdir()
        for stem, caption in rows:
            Image.new("RGB", (32, 24), (10, 20, 30)).save(dataset / f"{stem}.png")
            (dataset / f"{stem}.txt").write_text(caption, encoding="utf-8")
        return dataset

    def test_unnamed_skips_every_worker_and_model_lookup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            src = self.create_data(root, [("unnamed", "Subjects: A blue creature.")])
            result = prepare(src, root / "out", root / "nonexistent.json", stages=lambda *args: self.fail("worker ran"))
            self.assertEqual(result["named_images"], 0)
            record = json.loads(Path(result["manifest"]).read_text())["images"]["unnamed.png"]
            self.assertEqual(record["regions"], [])

    def test_missing_config_blocks_without_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            src = self.create_data(root, [("named", "Subjects: Mi-Go stands.")])
            with self.assertRaises(FileNotFoundError):
                prepare(src, root / "out", root / "missing.json")
            self.assertFalse((root / "out").exists())
            model_config = self.create_models(root)
            config = json.loads(model_config.read_text())
            config["editor_diffusion"] = "shards.json"
            (root / "shards.json").write_text('{"parts":["missing.safetensors"]}', encoding="utf-8")
            model_config.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "diffusion shard"):
                resolve_models(model_config)

    def test_preparation_exports_only_reviewed_mask_and_short_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            src = self.create_data(root, [
                ("keep", "Subjects: Mi-Go stands with wings spread.\nPrompt: A mountain scene."),
                ("wrong", "Subjects: Mi-Go stands with wings spread."),
                ("reject", "Subjects: Mi-Go stands with wings spread."),
                ("unnamed", "Subjects: A blue creature."),
                ("skipped", "Subjects: Yig has wings."),
            ])
            (src / "keep.name.txt").write_text("/@mi_go/", encoding="utf-8")
            (src / "skipped.name.txt").write_text("", encoding="utf-8")
            output = root / "out"

            def fake_stages(work, settings, jobs):
                names = {j["image"] for j in jobs}
                self.assertEqual(names, {"keep.png", "wrong.png", "reject.png"})
                self.assertEqual(settings["subject_boost_mode"], "named")
                receipts = {}
                for job in jobs:
                    item = work / job["id"]
                    node = {"id": "person-1", "kind": "character", "name": "Mi-Go", "phrase": "Mi-Go stands", "head": [1, 1, 7, 8]}
                    if job["image"] == "wrong.png":
                        node["name"] = "Azathoth"
                    (item / "hierarchy.json").write_text(json.dumps({"regions": [node]}), encoding="utf-8")
                    rgba = Image.open(item / "scene.png").convert("RGBA")
                    alpha = Image.new("L", rgba.size)
                    ImageDraw.Draw(alpha).rectangle((1, 1, 8, 12), fill=255)
                    rgba.putalpha(alpha)
                    rgba.save(item / "person-1.cutout.png")
                    receipts[job["id"]] = {"person-1": {"accepted": job["image"] != "reject.png", "kind": "character"}}
                (work / "dataset-review.json").write_text(json.dumps(receipts), encoding="utf-8")

            with patch("prepare_subject_boost.shutil.disk_usage") as space:
                space.return_value.free = 10_000_000_000
                result = prepare(src, output, self.create_models(root), stages=fake_stages)
            self.assertEqual(Path(result["manifest"]), output / MANIFEST)
            self.assertEqual(result["boosted_images"], 1)
            data = json.loads((output / MANIFEST).read_text())
            self.assertEqual(data["format"], FORMAT)
            self.assertEqual(len(data["images"]), 5)
            row = data["images"]["keep.png"]
            self.assertEqual(row["name_caption_sha256"], digest(src / "keep.name.txt"))
            region, = row["regions"]
            self.assertEqual((region["name"], region["caption"]), ("Mi-Go", "Mi-Go"))
            self.assertEqual(region["sha256"], digest(output / region["mask"]))
            with Image.open(output / region["mask"]) as image:
                self.assertEqual((image.format, image.mode, image.size), ("PNG", "L", (32, 24)))
            for key in ("wrong", "reject", "unnamed", "skipped"):
                self.assertEqual(data["images"][key + ".png"]["regions"], [])


if __name__ == "__main__":
    unittest.main()
