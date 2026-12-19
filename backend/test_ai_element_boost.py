from pathlib import Path
import json
import tempfile
import unittest

from PIL import Image

from ai_element_boost_cache import CACHE_FILE, CACHE_FORMAT, digest, validate_cache
from aitk_bridge import inspect_job
from ai_element_boost.quality import approve_quality


class ElementBoostTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name)
        self.src=root/"source"
        self.cache=root/"cache"
        self.src.mkdir()
        self.cache.mkdir()
        self.image=self.src/"photo.png"
        Image.new("RGB",(48,32),"blue").save(self.image)
        self.caption=self.src/"photo.txt"
        self.caption.write_text("full caption",encoding="utf-8")
        self.mask=self.cache/"photo.png"
        Image.new("L",(48,32),255).save(self.mask)
        self.rows={"photo.png": {"image_sha256":digest(self.image),
                   "caption_sha256":digest(self.caption),"mask":"photo.png","mask_sha256":digest(self.mask)}}
        self.receipt()

    def receipt(self):
        (self.cache/CACHE_FILE).write_text(json.dumps({"format":CACHE_FORMAT,"images":self.rows}),encoding="utf-8")

    def job(self, **options):
        ds={"folder_path":str(self.src),"resolution":[512],"caption_ext":"txt",**options}
        process={"model":{"arch":"moss_image","name_or_path":"model"},
                 "network":{"type":"lora","linear":16,"linear_alpha":16},
                 "train":{"optimizer":"adamw","batch_size":1,"steps":2,"dtype":"bf16"},
                 "datasets":[ds]}
        return inspect_job({"config":{"process":[process]}})

    def test_opt_in_default_and_conflict(self):
        plan=self.job(kohaku_qwen_mask_cache=str(self.cache))
        errors=plan.get("errors",[])
        self.assertFalse(any("AI Element Boost" in e or "Unmapped dataset setting" in e for e in errors),errors)
        self.assertIn("external_mask_policies", plan["compat"])
        policy=plan["compat"]["external_mask_policies"][0]
        self.assertEqual(policy["folder"], str(self.cache))
        self.assertAlmostEqual(policy["floor"], .75)
        self.assertEqual(policy["ai_element_boost_cache_sha256"], digest(self.cache/CACHE_FILE))
        self.assertFalse(self.job()["compat"].get("external_mask_policies"))
        conflict=self.job(kohaku_qwen_mask_cache=str(self.cache),alpha_mask=True)
        self.assertTrue(any("cannot be combined" in x for x in conflict["errors"]))
        self.assertTrue(any("greater than zero" in x for x in self.job(kohaku_qwen_mask_cache=str(self.cache),kohaku_qwen_mask_floor=0)["errors"]))

    def test_receipt_rejects_stale_inputs_or_unrelated_files(self):
        self.assertEqual(validate_cache(self.cache,self.src),digest(self.cache/CACHE_FILE))
        self.caption.write_text("changed",encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"changed"):
            validate_cache(self.cache,self.src)
        self.caption.write_text("full caption",encoding="utf-8")
        Image.new("L",(48,32),0).save(self.cache/"extra.png")
        with self.assertRaisesRegex(ValueError,"unexpected"):
            validate_cache(self.cache,self.src)

    def test_review_will_not_accept_two_people_with_positive_flags(self):
        clean={"decision":"approve","recognizable":True,"mostly_target":True,"foreign_parts":False}
        self.assertTrue(approve_quality({**clean,"reason":"One full figure; no second person or extra object."}))
        self.assertFalse(approve_quality({**clean,"reason":"The cutout contains two distinct people. This is not a single character mask."}))
        self.assertFalse(approve_quality({**clean,"reason":"The cutout includes both people with no clear separation."}))
        self.assertFalse(approve_quality({**clean,"foreign_parts":True,"reason":"A different person's dress is left in the mask."}))
        self.assertFalse(approve_quality({**clean,"decision":"uncertain","reason":"Could not establish ownership."}))

    def test_missing_approved_region_is_valid(self):
        self.mask.unlink()
        self.rows["photo.png"].update(mask=None,mask_sha256=None)
        self.receipt()
        self.assertEqual(validate_cache(self.cache,self.src),digest(self.cache/CACHE_FILE))
        policy=self.job(kohaku_qwen_mask_cache=str(self.cache))["compat"]["external_mask_policies"][0]
        self.assertEqual(policy["folder"],str(self.cache))


def main():
    result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(ElementBoostTests))
    return 0 if result.wasSuccessful() else 1


if __name__=="__main__":
    raise SystemExit(main())
