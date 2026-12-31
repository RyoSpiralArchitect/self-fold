"""Cross-check frequency matching and why an extra conservation rule is fallible."""
from itertools import permutations, product
import unittest

from provenance.stored_start_20261227 import followup, reach


def answers(table, j):
    return "".join(str(person if h == j else table[h] ^ origin ^ flip)
                   for origin, flip, person, h, _ in product(range(2), range(2), range(2), range(4), range(2)))


class Followup(unittest.TestCase):
    def test_balance_is_necessary_but_insufficient(self):
        true = answers((0, 1, 1, 0), 1)
        inverted = answers((0, 1, 0, 0), 1)
        swapped = answers((1, 1, 0, 0), 1)
        self.assertEqual(len({true, inverted, swapped}), 3)
        for record in (true, inverted, swapped):
            self.assertEqual(reach.consistent(record, 1), (True, True))
        self.assertFalse(followup.both_names(inverted, 1))
        self.assertTrue(followup.both_names(true, 1))
        self.assertTrue(followup.both_names(swapped, 1))

    def test_preserve_order_frequencies_and_include_identity(self):
        members, choices = [], (2, 0, 0)
        for i, mask in enumerate((3, 5, 6)):
            menu = [dict(s=0, r=r, clause=1, j=0, mask=mask, noun="robots", names="red blue",
                         passed=int(i != r), target=int(i != r), kept=1) for r in range(4)]
            members.append((menu[choices[i]], menu))
        result = followup.permuted(members, "mask")
        self.assertEqual(result["blocks"], 1)
        for metric in followup.METRICS:
            brute = sum(sum(menu[r][metric] for (_, menu), r in zip(members, order, strict=True))
                        for order in permutations(choices))
            self.assertEqual(brute/6, result["numerators"][metric]/result["denominator"])
        with self.assertRaises(ValueError):
            followup.permuted(members[:-1], "mask")
