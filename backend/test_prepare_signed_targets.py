import unittest
from prepare_signed_targets import target_inventory, _bank, compatible_target_bank, render_config_digest
from signed_target_manifest import SignedSlot

class SignedTargetPlanning(unittest.TestCase):
    def test_deterministic_reuse_and_independent_name_draws(self):
        full=SignedSlot('first','full','Mi-Go unfolding its wings')
        name=SignedSlot('first','name','/@mi_go/')
        slots={8:full,1:full,2:name,3:name}
        rows, updates=target_inventory(slots,768,321)
        self.assertEqual((rows,updates),target_inventory(dict(reversed(list(slots.items()))),768,321))
        self.assertEqual(len(rows),3)
        self.assertEqual(updates['1'],updates['8'])
        self.assertNotEqual(updates['2'],updates['3'])
        bank=_bank({'by_update': updates},[dict(row,sha256='0'*64) for row in rows])
        self.assertEqual([row['update'] for row in bank['rows']],[1,2,3,8])
        self.assertTrue(all('prompt' not in row for row in bank['rows']))

    def test_cache_identity_ignores_run_bookkeeping_only(self):
        config = {"RUN_NAME": "a", "OUTPUT_DIR": "here", "SAMPLE_CFG": 4.0}
        before = render_config_digest(config)
        self.assertEqual(before, render_config_digest(config | {"RUN_NAME": "b", "OUTPUT_DIR": "there"}))
        self.assertNotEqual(before, render_config_digest(config | {"SAMPLE_CFG": 3.0}))
        base = {"render_config_sha256": before, "source_sha256": "weights"}
        self.assertTrue(compatible_target_bank(base, base, "unrelated"))
        legacy = {"draft_config_sha256": "exact", "source_sha256": "weights"}
        self.assertTrue(compatible_target_bank(legacy, base, "exact"))
        self.assertFalse(compatible_target_bank(legacy, base, "different"))
        self.assertFalse(compatible_target_bank(base | {"source_sha256": "changed"}, base, "exact"))

    def test_refuses_empty_slots_and_invalid_size(self):
        for slots,width in [({},768),({1:SignedSlot('a','full','A')},64)]:
            with self.assertRaises(ValueError):
                target_inventory(slots,width,123)

    def test_signed_fill_respects_native_three_argument_callback(self):
        from unittest.mock import patch
        import signed_step_inputs
        dataset,batch,items,images=object(),object(),object(),{'sample':'output.png'}
        with patch.object(signed_step_inputs,'fill_generated') as fill:
            signed_step_inputs.make_target_fill(images)(dataset,batch,items)
        fill.assert_called_once_with(dataset,batch,items,images=images)
