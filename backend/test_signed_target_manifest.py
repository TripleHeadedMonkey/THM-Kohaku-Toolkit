import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from signed_target_manifest import SignedSlot, caption_digest, load_signed_targets


class SignedManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / "manifest.json"
        self.img = self.root / "image.png"
        self.img.write_bytes(b'fixture: image integrity is checked here, decoding is the caller\'s job')
        src = "a" * 64
        self.src = src
        prompt = "/@mi_go/"
        data = dict(stem="image", file="image.png", sha256=hashlib.sha256(self.img.read_bytes()).hexdigest(),
                    caption_sha256=caption_digest(prompt))
        self.manifest = dict(source_sha256=src, adapter=None, coefficient=-0.5,
                             by_update={"4": "image", "6": "image"},
                             targets=[dict(data, key="image", prompt=prompt, kind="name", updates=[4, 6])],
                             rows=[dict(data, update=i, caption_kind="name") for i in [4, 6]])
        self.slots = {i: SignedSlot("image", "name", prompt) for i in [4, 6]}

    def load(self):
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")
        return load_signed_targets(self.path, self.slots, source_sha256=self.src, coefficient=-0.5)

    def test_accepts_digest_only_rows_and_reuses_one_receipt(self):
        self.assertEqual(self.load(), {4: self.img, 6: self.img})

    def test_rejects_caption_mismatch_even_with_valid_file(self):
        self.manifest["rows"][0]["caption_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "planned caption"):
            self.load()

    def test_rejects_duplicate_steps(self):
        self.manifest["rows"][1]["update"] = 4
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.load()

    def test_rejects_unapproved_file_path(self):
        self.manifest["targets"][0]["file"] = "../image.png"
        with self.assertRaisesRegex(ValueError, "basename"):
            self.load()

    def test_rejects_changed_contents(self):
        self.img.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.load()

    def test_rejects_stale_source_weights(self):
        self.manifest["source_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "frozen base"):
            self.load()


if __name__ == "__main__":
    unittest.main()
