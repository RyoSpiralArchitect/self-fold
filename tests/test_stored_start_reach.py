"""Only equality and inversion information is available to the 64-answer check."""
from itertools import product
import unittest

from provenance.stored_start_20261227 import reach


def choices(j, mask=3, invert=()):
    return "".join(str((owner if k == j else ((mask >> k) & 1) ^ origin ^ flip) ^ (k in invert))
                   for origin, flip, owner, k, _ in product(range(2), range(2), range(2), range(4), range(2)))


class Check(unittest.TestCase):
    def test_correct_including_consistent_inversions(self):
        for j in range(4):
            for mask in (3, 5, 6, 9, 10, 12):
                correct = choices(j, mask)
                self.assertEqual(reach.consistent(correct, j), (True, True))
                for k in range(4):
                    inverted = choices(j, mask, (k,))
                    self.assertNotEqual(inverted, correct)
                    self.assertEqual(reach.consistent(inverted, j), (True, True))

    def test_corrupt_one_position_at_a_time(self):
        for j in range(4):
            correct = choices(j)
            for i, char in enumerate(correct):
                for replacement in ("?", str(1-int(char))):
                    damaged = correct[:i]+replacement+correct[i+1:]
                    destination = (i//2)%4 == j
                    self.assertEqual(reach.consistent(damaged, j), (not destination, destination))
            self.assertEqual(reach.consistent("0"*64, j), (False, False))
            self.assertEqual(reach.consistent("?"*64, j), (False, False))

    def test_incomplete_block(self):
        for block in ("0"*63, "0"*65, "1"*63+"x"):
            with self.assertRaises(ValueError):
                reach.consistent(block, 0)

    def test_no_mix_and_match_between_clauses(self):
        left = dict.fromkeys(reach.ALL, 0)
        right = left.copy()
        left[0, 0], right[0, 1] = 4, 4
        self.assertEqual(reach.reach(left, right, reach.ALL), (0, 4))
        left[0, 1] = 1
        self.assertEqual(reach.reach(left, right, reach.ALL), (1, 4))
        right[0, 0] = 4
        self.assertEqual(reach.reach(left, right, reach.ALL), (4, 4))

    def test_distinguish_reporting_from_downstream(self):
        good = dict(answers=choices(2), target=1, kept=1, controls=1, passed=1, exact=1, greedy=0)
        bad = dict(good, exact=0, passed=0)
        self.assertEqual(reach.level(good, good), 4)
        self.assertEqual(reach.level(good, bad), 3)
        for flag, expected in (("controls", 2), ("kept", 1), ("target", 0)):
            self.assertEqual(reach.level(dict(good, passed=0, **{flag: 0}), bad), expected)
        with self.assertRaises(ValueError):
            reach.level(good, dict(good, answers=choices(0)))
