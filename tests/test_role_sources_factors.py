"""Known-answer mechanisms for role, name-position and support diagnostics."""

from itertools import product
import unittest

from experiments.relay_distillation import role_sources_factors as f
from experiments.relay_distillation import role_sources_panel as p, role_sources_units as u
from provenance.role_sources_20261226 import attribution

KEYS = {("word-transfer-hammers-03", c, 0, 1) for c in p.ORDERS}


def assignments(source, key, d):
    s, a, v, b = map(int, source)
    c = key[1]
    return (d, d ^ s, d ^ v, c, c ^ a, c ^ b)


def fake(mechanism):
    data = {}
    for mode, key in product(f.FULL, KEYS):
        votes = []
        for d in p.ORDERS:
            choice = mechanism(*assignments(mode, key, d))
            pair = [[1., 0., 1], [0., 1., 1]]
            votes.append(pair + (pair if not choice else pair[::-1]) + pair + pair)
        data.setdefault(mode, {})[key] = u.score(votes, [0]*4, 1, 0)
    return data


class RoleCrossing(unittest.TestCase):
    def test_change_one_cause_at_a_time(self):
        for axis_index, axis in enumerate(f.AXES):
            seen = set()
            for left, right, swap, _ in f.contrasts(KEYS, axis):
                for d in p.ORDERS:
                    x = assignments(*left, d)
                    y = assignments(*right, d ^ swap)
                    self.assertEqual([a ^ b for a, b in zip(x, y, strict=True)],
                                     [int(k == axis_index) for k in range(6)])
                    self.assertNotIn(x, seen)
                    self.assertNotIn(y, seen)
                    seen.update((x, y))
            self.assertEqual(len(seen), 64)

    def test_exact_source_and_sentence_rules(self):
        for n, source in enumerate(f.AXES[:3]):
            for ending in ("role", "first", "last", "alt"):
                def choose(*inputs):
                    return inputs[n] ^ (inputs[n+3] if ending in ("first", "last") else 0) ^ int(
                        ending in ("last", "alt"))
                name = source if ending == "role" else f"{source}_{ending}"
                data = fake(choose)
                result = f.patterns(data, KEYS)["all_orders"]
                self.assertEqual(result["patterns"], {name: 1})
                self.assertEqual(result["protected"], {name: 1})
                switches = f.switches(data, KEYS)
                for other in f.AXES[:3]:
                    if source != other:
                        self.assertEqual(switches[other]["patterns"], {"same": 16})
                label = dict(role="same", first="follows", last="inverse", alt="same")[ending]
                self.assertEqual(switches[source+"_order"]["patterns"], {label: 16})

    def test_incomplete_original_order_has_no_counterpart(self):
        data = fake(lambda d, s, v, c, a, b: 1-v)
        selected = {k for k in KEYS if k[1] == 1}
        self.assertEqual(f.patterns(data, selected)["all_orders"]["n"], 0)
        self.assertEqual(f.switches(data, selected)["editor_order"]["n"], 0)
        self.assertEqual(f.switches(data, selected)["visible"]["patterns"], {"inverse": 8})
        self.assertEqual(f.patterns(data, selected)["aligned"]["patterns"], {"visible_alt": 1})
        previous = data["0010"]
        self.assertTrue(all(previous[k].complete for k in selected))
        self.assertTrue(all(not data["0000"][k].complete for k in selected))

    def test_independent_historical_ambiguity(self):
        for algorithm in (lambda d, s, v, *rest: d, lambda d, s, v, *rest: s,
                          lambda d, s, v, *rest: v ^ 1):
            data = fake(algorithm)
            self.assertTrue(all(data["0010"][k].complete for k in KEYS))
        always = fake(lambda *args: 0)
        self.assertEqual(f.patterns(always, KEYS)["all_orders"]["patterns"], {"unchanged": 1})

    def test_change_one_input_from_the_previously_ambiguous_route(self):
        for name, (route, change_c, change_d) in attribution.PERTURB.items():
            if name == "remove_visible_roles":
                self.assertEqual((route, change_c, change_d), ("rows/0", False, False))
                continue
            for key, d in product(KEYS, p.ORDERS):
                t, c, i, j = key
                x = assignments("0010", key, d)
                y = assignments(route, (t, c ^ change_c, i, j), d ^ change_d)
                self.assertEqual([a ^ b for a, b in zip(x, y, strict=True)],
                                 [int(k == name) for k in f.AXES])

        for n, source in enumerate(f.AXES[:3]):
            # Only default-last begins with an exact response for this name-position rule.
            def first_or_last(*inputs):
                return inputs[n] ^ inputs[n+3] ^ int(n != 2)
            result = fake(first_or_last)
            for label in ("rows/0", "rows/1"):
                result[label] = result["0010"]
            selected = attribution.on_previous_success(result, {k for k in KEYS if k[1] == 1})
            self.assertEqual(selected["n"], 1)
            for name in f.AXES:
                label = "both_reversed" if name in (source, source+"_order") else "same"
                self.assertEqual(selected["perturbations"][name]["protected"], {label: 1})

    def test_raw_label_lookup(self):
        sample = {"moves": {}}
        for own, other in f.cross.patch_pairs():
            mapping = {k: (own, other, k) for k in f.cross.prefixes(own, other)}
            sample["moves"][own+"-"+other] = {"arms": {"copy": {"answers": mapping}}}
        visited = set()
        for c, d in product(p.ORDERS, repeat=2):
            for source in f.FULL:
                cell = f.answers(sample, "copy", c, d, source)
                self.assertNotIn(cell, visited)
                visited.add(cell)
            self.assertEqual(f.answers(sample, "copy", c, d, "0010"),
                             (f.cross.ROLE[c, d], f.cross.ROLE[c, d], f.cross.ROLE[c, 1-d]))
            self.assertEqual(f.answers(sample, "copy", c, d, "neutral_00"),
                             ("rows", "rows", f.cross.ROLE[c, d]))
            self.assertEqual(f.answers(sample, "copy", c, d, "rows/1"),
                             (f.cross.ROLE[c, d], f.cross.ROLE[c, 1-d], "rows"))
        self.assertEqual(len(visited), 64)
