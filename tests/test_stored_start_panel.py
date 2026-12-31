"""Reproduce the observed cohort without changing previous reports or assignments."""
import unittest
from itertools import product

from experiments.relay_distillation import stored_start_panel as s


class Panel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.banks = s.panels()
        cls.old = s.f.written(cls.banks)
        cls.cases = [x for bank in cls.banks.values() for x in bank["cases"]]

    def test_support(self):
        members = s.cohorts()
        self.assertEqual(len(members), 1152)
        self.assertEqual(sum(r["own"] for r in members.values()), 42)
        self.assertEqual(sum(r["focus"] for r in members.values()), 252)
        self.assertEqual(sum(r["success"] for r in members.values()), 98)
        self.assertTrue(all(not v["own"] or v["focus"] for v in members.values()))
        self.assertFalse(any(v["success"] and v["focus"] for v in members.values()))

    def test_previous_prompts_and_balanced_starts(self):
        self.assertEqual(s.WORDS, ("ON/OFF", "OFF/OFF", "OFF/ON", "ON/ON"))
        for case in self.cases:
            observed = self.old[case["id"]]
            for k, alias in s.archives(case).items():
                report = observed["reports"][alias]
                s.q.verify_output(report, observed["captures"][str(k)], s.q.request(case, (k+1)%4, 0))
            parts = case["text"].splitlines()
            for k in s.STARTS:
                stored = s.q.source(case, k).splitlines()
                self.assertEqual(stored, parts[k:4]+parts[:k]+parts[4:])
                self.assertEqual(stored[4:], parts[4:])

    def test_all_orders_preserve_bytes_of_lines_even_if_wrong(self):
        example = self.cases[0]
        for k, h in product(range(4), repeat=2):
            written = s.q.visible(example, example["mask"], (k+1)%4)
            self.assertEqual(s.order(written, k, h), s.q.visible(example, example["mask"], h))
            text = " wrong  \n\t2\n3a\n4 "
            self.assertCountEqual(s.order(text, k, h).split("\n"), text.split("\n"))
            self.assertEqual(s.order(text+"\n", k, h), text+"\n")
            self.assertEqual(s.order("", k, h), "")
        self.assertEqual(s.order("A\nB\nC\nD", 0, 0), "D\nA\nB\nC")
