"""Report boundary checks, including censored and empty generations."""

import unittest
from experiments.relay_distillation import role_sources_receipts as r


def emitted(ids, stop, token, text=""):
    return dict(token_ids=ids, stop=stop, stop_token_id=token, text=text,
                text_sha256=r.sha(text.encode()))


class WriterBoundaries(unittest.TestCase):
    def test_keep_even_empty_or_censored(self):
        for row in (emitted([], "eos", 1), emitted([11] * 127, "eos", 107),
                    emitted([11] * 128, "length", None)):
            r.verify_generation(row, [1, 107])

    def test_reject_inconsistent_receipts(self):
        for row in (emitted([11] * 128, "eos", 107), emitted([11] * 127, "length", None),
                    emitted([], "eos", 2), emitted([1], "eos", 1),
                    dict(emitted([], "eos", 1), text="modified")):
            with self.assertRaises((ValueError, AssertionError, RuntimeError)):
                r.verify_generation(row, [1, 107])

    def test_wrong_start_or_switched_prompt(self):
        case = r.read(r.p.HERE / "reed/candidates.json")["cases"][0]
        states = {k: dict(physical=size, next_position=392, sha256=r.sha(k.encode()))
                  for k, size in (("P", 66), ("Z", 8))}
        reports = {m: dict(emitted([], "eos", 1), start_sha256=states[m[0]]["sha256"])
                   for m in r.FORMATS}
        row = dict(id=case["id"], requests=r.requests(case), source_text_sha256=case["text_sha256"],
                   runtime_sha256="run", states=states, reports=reports)
        r.verify_written(row, case, "run", [1])
        for bad in (dict(row, reports=dict(reports, Z4=reports["P4"])),
                    dict(row, requests=dict(row["requests"], P4=row["requests"]["Z6"]))):
            with self.assertRaises((ValueError, AssertionError, RuntimeError)):
                r.verify_written(bad, case, "run", [1])
