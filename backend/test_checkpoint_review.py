import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from checkpoint_review import approval_guard,ReviewPause
class Tests(unittest.TestCase):
    def test_two_checkpoints_requires_review_and_never_deletes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'run'; marker=root/'review.json';parent=out/'checkpoints';parent.mkdir(parents=True)
            for step in (96,192):
                p=parent/f'step_{step:08d}';p.mkdir()
                for name in ('state.json','optim.pt','rng.0.pt','trainable.safetensors'):(p/name).write_bytes(b'test')
            original=lambda:SimpleNamespace(ordered=[]);entry=SimpleNamespace(build_callbacks=original)
            with approval_guard(entry,{'KEEP_LAST':0,'SAVE_EVERY':96,'STEPS':960},out,marker,pause_after=0):
                callback=entry.build_callbacks().ordered[-1]
                with self.assertRaises(ReviewPause):callback.on_step_end(SimpleNamespace(step=192),None)
                self.assertTrue(marker.is_file());self.assertEqual(len(list(parent.iterdir())),2)
            self.assertIs(entry.build_callbacks,original)
    def test_automatic_pruning_rejected(self):
        entry=SimpleNamespace(build_callbacks=lambda:None)
        with self.assertRaises(ValueError):
            with approval_guard(entry,{'KEEP_LAST':1,'SAVE_EVERY':96},Path('.'),Path('x')):pass
if __name__=='__main__':unittest.main()
