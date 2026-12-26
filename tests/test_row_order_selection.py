"""The offline check cannot receive the reference or steal a word from each report."""
from collections import Counter
import inspect
from itertools import product
import unittest

from experiments.relay_distillation import row_order_panel as q, row_order_selector as rule
from experiments.relay_distillation.active_edit_panel import read


def sentence(names, mask, shift):
    order = rule.LAYOUT[shift:] + rule.LAYOUT[:shift]
    return "\n".join(f"{names[(mask>>rule.LAYOUT.index(addr))&1]} applies at {addr}." for addr in order)


class Selection(unittest.TestCase):
    def test_public_input_only(self):
        self.assertEqual(list(inspect.signature(rule.decide).parameters), ["names", "original", "shifted"])
        for a, b in product(range(16), repeat=2):
            def decide(names):
                return rule.decide(names, sentence(names, a, 0), sentence(names, b, 1))
            result = decide(("a", "b"))
            self.assertEqual(result, decide(("white quartz", "black quartz")))
            self.assertEqual(result.syntax, 1)
            # ON/OFF is bit 0 here because indices follow display order in this fixture.
            first_suspect = a % 2 == 0 and b % 2 == 1
            second_suspect = b & 2 == 0 and a & 2 != 0
            self.assertEqual(result.cue, 0 if second_suspect and not first_suspect else 1)

    def test_invalid_is_never_repaired(self):
        names = ("left", "right")
        a, b = sentence(names, 3, 0), sentence(names, 3, 1)
        self.assertEqual(rule.decide(names, a, b+"\n").cue, 0)
        self.assertEqual(rule.decide(names, a+"\n", b).cue, 1)
        self.assertEqual(rule.decide(names, b, a).reasons, "both_invalid")
        self.assertEqual(rule.decide(names, "no", "bad").cue, 1)
        self.assertEqual(rule.decide(names, a, b.replace("ON/ON", "OFF/ON")).cue, 0)
        with self.assertRaises(ValueError):
            rule.decide(("same", "same"), a, b)

    def test_development_selection(self):
        predictions = read(q.HERE/"development_choices.json")["predictions"]
        self.assertEqual(len(predictions), 384)
        self.assertEqual(Counter(x["cue"] for x in predictions.values()), {0: 7, 1: 377})
        self.assertEqual(Counter(x["syntax"] for x in predictions.values()), {0: 1, 1: 383})
