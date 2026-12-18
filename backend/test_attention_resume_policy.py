"""CPU regression checks for the opt-in exception to strict resume."""
import unittest
from types import SimpleNamespace

from skins.resume_recipe import KEY, RecipeParts, resume_recipe


class AttentionResumePolicyTests(unittest.TestCase):
    def test_only_explicit_attention_change_can_pass(self):
        save = {'TRAIN_ATTENTION_BACKEND': 'math', 'BATCH_SIZE': 1}
        optimizer = object()
        payload = {'state': {KEY: resume_recipe(save, {})}, 'optimizer': optimizer}

        def restore(saved, output):
            output.append(saved['optimizer'])

        inner = SimpleNamespace(restore=restore)
        for opt_in, batch, allowed in ((False, 1, False), (True, 1, True), (True, 2, False)):
            with self.subTest(opt_in=opt_in, batch=batch):
                settings = {'TRAIN_ATTENTION_BACKEND': 'efficient', 'BATCH_SIZE': batch,
                            'ALLOW_RESUME_ATTENTION_CHANGE': opt_in}
                parts = RecipeParts(inner, resume_recipe(settings, {}), True, attention_change=opt_in)
                output = []
                if allowed:
                    parts.restore(payload, output)
                    self.assertEqual(output, [optimizer])
                    self.assertEqual(parts.applied, ['training_attention_backend'])
                else:
                    with self.assertRaisesRegex(ValueError, 'Strict resume differs'):
                        parts.restore(payload, output)
                    self.assertEqual(output, [])

    def test_approval_cannot_change_recipe_identity(self):
        k = {'TRAIN_ATTENTION_BACKEND': 'math'}
        self.assertEqual(resume_recipe(k, {}), resume_recipe({**k, 'ALLOW_RESUME_ATTENTION_CHANGE': True}, {}))


if __name__ == '__main__':
    unittest.main()
