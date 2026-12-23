from pathlib import Path
import json
import tempfile
import unittest
from signed_resume import KEY, CONTRAST, FILES, audit_summary, input_identity, resume_offset

class SignedResumeTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.cp = self.root / "step_00000002"
        self.cp.mkdir()
        for f in FILES:
            (self.cp / f).write_text("fixture")
        self.state = dict(step=2, samples=2, world=1, loader=dict(start=2), **{CONTRAST: {KEY: "same"}})
        self.cfg = {"RESUME": str(self.cp)}
        self.save_state()

    def save_state(self):
        (self.cp / "state.json").write_text(json.dumps(self.state))

    def test_valid_and_legacy(self):
        self.assertEqual(resume_offset(self.cfg, 3, "same"), 2)
        self.state.pop(CONTRAST)
        self.save_state()
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            resume_offset(self.cfg, 3, "same")

    def test_mismatched_resume_is_not_fresh(self):
        for cfg, total, ident in ((self.cfg, 3, "changed"),
                                  (self.cfg, 2, "same"),
                                  ({"RESUME": "latest"}, 3, "same")):
            with self.assertRaises(ValueError):
                resume_offset(cfg, total, ident)
        self.state["loader"]["start"] = 1
        self.save_state()
        with self.assertRaisesRegex(ValueError, "schedule"):
            resume_offset(self.cfg, 3, "same")

    def test_identity_matches_run_branches_but_not_changed_inputs(self):
        root = self.root
        assets = [root / name for name in ("weights", "plan", "masks", "targets", "a.b.png", "a.b.name.txt")]
        for p in assets:
            p.write_text(p.name)
        w, plan, masks, targets, image, name = assets
        cfg = {"WEIGHTS": str(w), "STEPS": 3, "RUN_NAME": "control", "RESUME": ""}
        bank, rows = {"a.b": {"master": "A named subject"}}, [{"stem": "a.b"}]
        def identify(c=cfg):
            return input_identity(c, bank, rows, root, plan, masks, targets)
        before = identify()
        self.assertEqual(before, identify(cfg | self.cfg | {"RUN_NAME": "fork"}))
        self.assertNotEqual(before, identify(cfg | {"STEPS": 4}))
        image.write_text("Changed image bytes")
        self.assertNotEqual(before, identify())

    def test_only_original_signed_suffix_is_accepted(self):
        plan = [dict(update=i, stem=str(i), name_only=False, signed_negative=i == 3) for i in range(1, 4)]
        audit = [dict(kind="route", update=3, stem="3", name_only=False, signed=True), dict(kind="signed", update=3)]
        self.assertEqual(audit_summary(audit, plan, 2), {"route": 1, "signed": 1})
        with self.assertRaisesRegex(ValueError, "suffix"):
            audit_summary(audit, plan, 1)
        with self.assertRaisesRegex(ValueError, "suffix"):
            audit_summary(audit[:1], plan, 2)
