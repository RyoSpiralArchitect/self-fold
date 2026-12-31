"""Falsify the exchange criterion with isolated answers, inverted roles, ties and copy shortcuts."""
import unittest
from itertools import product

from experiments.relay_distillation import stored_start_panel as s, stored_start_views as design
from experiments.relay_distillation import stored_start_score as scoring
from experiments.relay_distillation import stored_start_writing as writer


def votes(mask, j=None, d=None):
    out = []
    for row, order in product(range(4), range(2)):
        physical = d if row == j else (mask >> row) & 1
        label = physical ^ order
        out.append([(-1.)**label, 0., scoring.u.LABELS[label]])
    return out


def fixture(case, s0, r, j, reverse=False, copy=False):
    data = {}
    for mask, d in product((case["mask"], 15-case["mask"]), range(2)):
        rid = case["table"].rsplit("-", 1)[0]+f"-{mask:02}-c{case['clause']}-d{d}"
        name = f"written{r}."
        by_key = {"hidden": dict(votes=votes(0, j, d)), name+"text": dict(votes=votes(mask))}
        for pos, original in (("own", mask), ("opposite", 15-mask)):
            by_key[name+pos] = dict(votes=votes(original, None if copy else j, d ^ reverse))
        data[rid, s0] = dict(aliases={k: k for k in by_key}, edits={f"set{j}": dict(cells=by_key)})
    return data


class PairChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.banks = s.panels()
        cls.first = cls.banks["reed"]["cases"][0]

    def test_shift_invariant_ideal_and_copy(self):
        for i, k, j in product(range(4), repeat=3):
            args = self.first, i, k, j
            def measured(**opts):
                return scoring.single_pair(self.first, j, i, k, "written", fixture(*args, **opts), True)
            perfect = measured()
            self.assertEqual((perfect["passed"], perfect["greedy"], perfect["target_hits"],
                              perfect["kept_hits"], perfect["motion"]), (1, 1, 16, 48, "C"*8))
            self.assertEqual((perfect["source_slot"], perfect["visible_slot"]),
                             ((s.q.DISPLAY.index(j)-i)%4, (s.q.DISPLAY.index(j)-k)%4))
            inverse = measured(reverse=True)
            self.assertTrue(inverse["coherent"] and inverse["stable"])
            self.assertFalse(inverse["passed"] or inverse["greedy"])
            self.assertEqual(inverse["motion"], "W"*8)
            copied = measured(copy=True)
            self.assertEqual((copied["passed"], copied["target_hits"], copied["follow"],
                              copied["kept_hits"]), (0, 8, 8, 48))

    def test_unreliable_writer_and_isolation(self):
        args = self.first, 2, 0, 2, "written"
        records = fixture(self.first, 0, 2, 2)
        self.assertFalse(scoring.single_pair(*args, records, False)["passed"])
        for d in (0, 1):
            rid = self.first["id"][:-1]+str(d)
            bank = records[rid, 0]["edits"]["set2"]["cells"]
            bank["hidden"] = bank["written2.opposite"]
        row = scoring.single_pair(*args, records, True)
        self.assertTrue(row["target"] and row["kept"])
        self.assertFalse(row["passed"] or row["greedy"] or row["controls"])

    def test_tie_and_protection_are_separate(self):
        records = fixture(self.first, 0, 0, 1)
        subset = records[self.first["id"], 0]["edits"]["set1"]["cells"]["written0.opposite"]["votes"]
        subset[6][0] = 0.
        row = scoring.single_pair(self.first, 1, 0, 0, "written", records, True)
        self.assertEqual((row["target"], row["passed"], row["greedy"], row["kept_hits"],
                          row["ties"], row["coherent"]), (1, 0, 1, 47, 1, 1))
        subset[3][0] = 0.
        row = scoring.single_pair(self.first, 1, 0, 0, "written", records, True)
        self.assertEqual((row["target_hits"], row["tie_pairs"], row["stable"]), (15, 1, 0))

    def test_scoring_matches_all_overlapping_routes_before_new_results(self):
        # Prior observations, remapped without synthetic re-encoding.
        reference = scoring.prior_index()
        subset, all_old = self.banks, s.f.written(self.banks)
        for bank, panel in subset.items():
            raw = {}
            for row in s.r.records(s.q.HERE/"evaluate", bank):
                links = {"hidden": "hidden"}
                for mode, old in design.PARITY.items():
                    for side in ("text", "own", "opposite"):
                        links[mode+"."+side] = row["aliases"][old+"."+side]
                raw[row["id"], 0] = dict(aliases=links, edits=row["edits"])
            inputs = {x["id"]: {"reports": {"0": all_old[x["id"]]["reports"]["next"]}}
                      for x in panel["cases"]}
            for case in panel["cases"]:
                if case["mask"] > 7 or case["donor"]:
                    continue
                for mode, j in product(design.PARITY, range(4)):
                    kind = mode[:-1]
                    exact = kind == "given" or s.quartet(case, 0, inputs)
                    out = scoring.single_pair(case, j, 0, int(mode[-1]), kind, raw, exact)
                    scoring.parity(out, reference)
        self.assertEqual(len(reference), 0)

    def test_writer_flags_even_if_only_a_newline(self):
        case = self.first
        text = s.q.visible(case, case["mask"], 1)
        output = {"reports": {"0": {"text": text+"\n", "token_ids": [2], "stop": "eos"}}}
        row = writer.one(case, 0, output)
        self.assertEqual((row["exact"], row["format_only"], row["wrong"]), (0, 1, 0))
