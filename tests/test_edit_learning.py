"""Regression checks for direction selection, sparse updates and paired retention."""

from importlib.util import find_spec
import unittest

from experiments.relay_distillation.edit_learning_panel import POSITIONS, split, unit_key
from experiments.relay_distillation.edit_learning_score import change
from experiments.relay_distillation.reverse_transfer import FORWARD, lock, opposite, read


class EditLearningTest(unittest.TestCase):
    def test_reverse_and_original_partition_the_eligible_development_inputs(self):
        original = {unit_key(u) for u in read(FORWARD / "qualified.json")["units"]}
        reverse = lock()["units"]
        self.assertTrue(all(opposite(u) in original for u in reverse))
        inverse = {unit_key(u) for u in reverse}
        self.assertFalse(inverse & original)
        self.assertEqual(inverse | original, {unit_key(u) for u in split("dev")[0]})
        self.assertEqual(len(split("fit")[0]), 12)

    def test_gains_on_two_tables_do_not_erase_a_lost_retention_case(self):
        def unit(table, category, hits):
            before = dict(category="initial", new_address_hits=2, restored_old_address_hits=4, other_two_hits=8)
            after = dict(category=category, new_address_hits=4, restored_old_address_hits=hits[0],
                         other_two_hits=sum(hits[2:]))
            return dict(table=table, clause=1, options=[table, "other"], recipient_op="set0", source_op="set1",
                        arms=dict(old=before, new=after), row_hits=dict(old=[4, 2, 4, 4], new=hits),
                        margins=dict(old=dict(new_row=[-2, -1]), new=dict(new_row=[1, 2])))

        gains = [unit(t, "source", [4, 4, 4, 4]) for t in ("first", "second")]
        self.assertTrue(change(gains, "old", "new")["criterion"])
        report = change([*gains, unit("third", "other", [4, 4, 3, 4])], "old", "new")
        self.assertFalse(report["criterion"])
        self.assertEqual(len(report["lost_three_row_retention"]), 1)
        self.assertIsNone(change([], "old", "new")["criterion"])

    @unittest.skipUnless(find_spec("transformers") and find_spec("torch"), "Optional native host")
    def test_only_selected_cache_positions_carry_gradient(self):
        import torch
        from experiments.kv_midpoint_20261202.kv_host import FullSnapshot
        from experiments.relay_distillation.edit_learning_native import inputs, patch

        def cache(fill):
            return FullSnapshot(tuple(tuple(torch.full((1, 2, 30, 4), fill, dtype=torch.bfloat16)
                                            for _ in range(2)) for _ in range(3)), 414)

        original, selected, idx = inputs(cache(2), cache(5), "cpu")
        self.assertEqual(idx.tolist(), [p - 384 for p in POSITIONS])
        gain = torch.ones(3, 2, 4, requires_grad=True)
        copied = patch(original, selected, gain, idx)
        self.assertTrue(torch.all(copied.layers[0][0].index_select(-2, idx) == 5))
        self.assertEqual(patch(original, selected, gain * 0, idx).sha256(), original.sha256())
        self.assertTrue(torch.all(copied.layers[2][1][..., -8:, :] == 2))
        copied.layers[2][1][..., idx[0], :].sum().backward()
        self.assertEqual(gain.grad.nonzero().tolist(), [[2, 1, 0]])
        self.assertEqual(gain.grad[2, 1, 0].item(), 24)


if __name__ == "__main__":
    unittest.main()
