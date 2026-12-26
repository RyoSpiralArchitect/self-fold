"""Only the four-line surface varies within an edit. Both a person and its complement matter."""
import unittest
from copy import deepcopy
from itertools import product

from experiments.relay_distillation import stored_start_views as design, stored_start_panel as s


def perfect_writing(banks):
    return {case["id"]: dict(reports={
        str(i): dict(text=s.q.visible(case, case["mask"], (i+1)%4), token_ids=[2], stop="eos")
        for i in s.STARTS})
        for panel in banks.values() for case in panel["cases"]}


def map_to_prior(record):
    alias = {"hidden": "hidden"}
    for mode, old in design.PARITY.items():
        for side in ("own", "opposite", "text"):
            alias[f"{mode}.{side}"] = record["aliases"][f"{old}.{side}"]
    out = dict(s=0, aliases=alias, edits=record["edits"], source=record["source"], questions=record["questions"])
    for field in ("text_sha256", "captures"):
        out[field] = {f"{m}.{side}": record[field][f"{old}.{side}"]
                      for m, old in design.PARITY.items() for side in ("own", "opposite")}
    return out


class ReadOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.banks = s.panels()
        cls.inputs = perfect_writing(cls.banks)
        cls.case = cls.banks["reed"]["cases"][0]

    def test_orders_cross_even_when_one_is_a_bad_report(self):
        for start in range(4):
            texts = design.materials(self.case, start, self.inputs)
            links = design.representative(texts)
            self.assertEqual(len(texts), 16)
            self.assertEqual(len(set(links.values())), 13)
            for k, side in product(range(4), ("own", "opposite")):
                mask = 3 if side == "own" else 12
                self.assertEqual(texts[f"written{k}.{side}"], s.q.visible(self.case, mask, k))
                self.assertEqual(links[f"written{k}.{side}"], f"given{k}.{side}")
            self.assertNotEqual(links["written0.own"], links["written0.text"])
        data = deepcopy(self.inputs)
        data["fresh-p0-laptops-12-c0-d0"]["reports"]["2"]["text"] = "wrong\nsurface"
        self.assertFalse(s.quartet(self.case, 2, data))
        self.assertTrue(s.quartet(self.case, 0, data))
        texts = design.materials(self.case, 2, data)
        links = design.representative(texts)
        for k in range(4):
            self.assertEqual(texts[f"written{k}.opposite"], "wrong\nsurface")
            self.assertEqual(links[f"written{k}.opposite"], "written0.opposite")
            self.assertEqual(links[f"written{k}.own"], f"given{k}.own")
        self.assertEqual(len(set(links.values())), 14)

    def test_schedule(self):
        budget = design.cost(self.banks, self.inputs)
        self.assertEqual(budget["records"], 4608)
        self.assertEqual(budget["archived_comparisons"], 479232)
        self.assertEqual(budget["nominal_judgments"], 3686400)
        self.assertEqual(budget["native_judgments"], 4608*4*8*13)

    def test_signed_parity_is_bitwise_on_scores_including_nonwinner(self):
        row = next(s.r.records(s.q.HERE/"evaluate", "reed"))
        mapped = map_to_prior(row)
        design.parity(mapped, row)
        altered = deepcopy(mapped)
        label = altered["aliases"]["written1.opposite"]
        altered["edits"]["set2"]["cells"][label]["votes"][2][1] += .125
        with self.assertRaises(ValueError):
            design.parity(altered, row)
        signed = deepcopy(row)
        name = signed["aliases"]["reset.own"]
        signed["edits"]["set0"]["cells"][name]["votes"][0][0] = -0.0
        positive = deepcopy(map_to_prior(signed))
        positive["edits"]["set0"]["cells"][name]["votes"][0][0] = 0.0
        with self.assertRaises(ValueError):
            design.parity(positive, signed)
        altered = deepcopy(mapped)
        altered["edits"]["set3"]["tail"]["sha256"] = "a"*64
        with self.assertRaises(ValueError):
            design.parity(altered, row)

    def test_archived_crosswalk_including_actual_miss(self):
        old = s.f.written(self.banks)
        before = design.check_prior(self.banks)
        swaps = 0
        n = 0
        for bank, panel in self.banks.items():
            samples = {k: {"reports": {"0": v["reports"]["next"]}} for k, v in old.items()}
            for case, prior in design.prior_cases(panel, bank, old, before):
                text = design.materials(case, 0, samples)
                paired = design.old.materials(case, old)
                for name, previous in design.PARITY.items():
                    for side in design.DISPLAYS:
                        self.assertEqual(text[name+"."+side], paired[previous+"."+side])
                design.parity(map_to_prior(prior), prior)
                swaps += text["written0.own"] != text["given0.own"]
                n += 1
        self.assertEqual((n, swaps), (1152, 14))
