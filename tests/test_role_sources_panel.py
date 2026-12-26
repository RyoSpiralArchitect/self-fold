"""Model-free invariants for the three source interventions."""

from itertools import product
import unittest

from experiments.relay_distillation import role_sources_panel as p


class FrozenPanel(unittest.TestCase):
    def test_support_and_text(self):
        tables = set()
        for bank, panel in p.candidates().items():
            self.assertEqual(p.read(p.HERE / bank / "candidates.json"), panel)
            for name, grid in p.tables(panel).items():
                self.assertNotIn(name, tables)
                tables.add(name)
                for c, d in product(range(2), repeat=2):
                    case = grid[c, d]
                    self.assertEqual(case["text"].splitlines()[:4], p.rows_only(grid[0, 0]).splitlines())
                    self.assertEqual(case["text"].splitlines()[4:],
                                     grid[1-c, d]["text"].splitlines()[4:][::-1])
                    self.assertFalse(p.rows_only(case) == p.rows_only(case, True))
                    self.assertEqual(case["partner_id"], grid[c, 1-d]["id"])
                    twin = name.rsplit("-", 1)[0] + f'-{15-case["mask"]:02}'
                    self.assertEqual(p.rows_only(case, True), p.rows_only(p.tables(panel)[twin][c, d]))
        self.assertEqual(len(tables), 96)
        self.assertEqual(len(p.PAIRINGS), 16)
        self.assertEqual(len(p.MOVES), 12)

    def test_writer_requests_hide_assignment_and_roles(self):
        panel = p.read(p.HERE / "reed/candidates.json")
        for roles in (False, True):
            prompts = {p.request(c["options"], roles) for c in panel["cases"]}
            self.assertEqual(len(prompts), 4)
            for prompt in prompts:
                self.assertNotIn("stored default action", prompt)
                self.assertEqual(prompt.count(" applies at "), 4)
                self.assertEqual(prompt.count("is the "), 2 * roles)
                self.assertFalse("A." in prompt or "B." in prompt)
