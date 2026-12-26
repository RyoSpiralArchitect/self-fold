"""The outlier rule uses no correct label. It can copy a shared error."""
from itertools import product
import unittest

from provenance.stored_start_20261227 import copy_reports as replay


class CopyRule(unittest.TestCase):
    def setUp(self):
        self.case = dict(options=("one", "two"))

    def report(self, mask, s):
        return replay.q.visible(self.case, mask, s)

    def inputs(self, mask, s):
        return [self.report(mask if i < 2 else 15-mask, s) for i in range(4)]

    def act(self, texts, s):
        return replay.act(texts, self.case["options"], replay.q.rotation(s))

    def test_single_swap_detected_at_every_index(self):
        for m, i, s in product((3, 5, 6, 9, 10, 12), range(4), range(4)):
            reference = self.inputs(m, s)
            texts = reference.copy()
            texts[i] = self.inputs(3 if m != 3 else 5, s)[i]
            flags, at, result = self.act(texts, s)
            self.assertTrue(flags["quartet"])
            self.assertEqual(at, i)
            self.assertEqual(result, reference)
            self.assertEqual(result[i], texts[i ^ 1])
            self.assertNotEqual(texts[i], reference[i])

    def test_two_people_can_agree_on_the_same_wrong_table(self):
        texts = self.inputs(3, 0)[:2]+self.inputs(5, 0)[2:]
        flags, at, result = self.act(texts, 0)
        self.assertEqual(flags["same"], [False, False])
        self.assertEqual(flags["opposite"], [True, True])
        self.assertTrue(flags["quartet"])
        self.assertEqual(at, -1)
        self.assertEqual(result, texts)

    def test_correct_minority_can_be_damaged(self):
        truth = self.inputs(3, 0)
        wrong = self.inputs(5, 0)
        mixed = [truth[0], *wrong[1:]]
        flags, at, result = self.act(mixed, 0)
        self.assertEqual(at, 0)
        self.assertTrue(flags["quartet"])
        self.assertEqual(result, wrong)
        self.assertNotEqual(result[0], truth[0])
        self.assertFalse(self.act(result, 0)[0]["quartet"])

    def test_unparseable_lines_do_not_authorize_repairs(self):
        texts = self.inputs(3, 1)
        texts[3] += "\n"
        flags, at, result = self.act(texts, 1)
        self.assertTrue(flags["quartet"])
        self.assertEqual(at, -1)
        self.assertEqual(result, texts)
