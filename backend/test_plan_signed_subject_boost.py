import unittest
from plan_signed_subject_boost import build_slots


class SignedPlanTests(unittest.TestCase):
    def test_order_counts_and_overlap(self):
        bank = {"a": {"name": "/@known/"}, "b": {}, "c": {"name": "not tagged"}}
        stems = ["b", "a", "c", "a"]
        opts = dict(names=2, signed=2, overlap=1, seed=7)
        rows = build_slots(stems, bank, **opts)
        self.assertEqual([row["stem"] for row in rows], stems)
        self.assertEqual([row["update"] for row in rows], [1, 2, 3, 4])
        self.assertEqual(sum(row["name_only"] for row in rows), 2)
        self.assertEqual(sum(row["signed_negative"] for row in rows), 2)
        self.assertEqual(sum(row["signed_negative"] and row["name_only"] for row in rows), 1)
        self.assertEqual(rows, build_slots(stems, bank, **opts))
        with self.assertRaisesRegex(ValueError, "eligible"):
            build_slots(stems, bank, **(opts | {"names": 3}))
