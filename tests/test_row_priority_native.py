"""Small CPU probes for row assignment, the original learner and the new weighted loss."""

from contextlib import ExitStack
from hashlib import sha256
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "Optional native dependencies")
class NativeRowWeights(unittest.TestCase):
    def make_batch(self):
        import torch
        from experiments.relay_distillation import row_priority_native as native

        units, plain, vectors, screen = [], [], {}, {}
        # The second set of directions revisits one donor pair. The learner groups by report.
        for rid, i, j in (("x", 0, 3), ("y", 1, 2), ("x", 3, 0)):
            units.append(dict(donor_ids=[rid+"0", rid+"1"], menu_order=0,
                              recipient_op=f"set{i}", source_op=f"set{j}"))
            vectors[f"{rid}0:0:set{i}:set{j}"] = [1 if r == j else 2 if r == i else .5 for r in range(4)]
        for (rids, _), ops in native.grouped(units).items():
            for i, j in ops:
                for rid in rids:
                    prompts = [dict(row=r, order=o, text=f"{rid} {r} {o}") for r in range(4) for o in range(2)]
                    screen[rid, i, j] = [dict(prompt_sha256=sha256(p["text"].encode()).hexdigest(),
                                               row=p["row"], order=p["order"], a=p["row"], b=p["order"])
                                          for p in prompts]
                    plain.append((None, None, None, prompts, torch.ones(8, device="cpu")))
        return plain, units, vectors, screen

    def test_expansion_matches_grouped_training_and_both_donors(self):
        from experiments.relay_distillation import row_priority_native as native
        output = native.attach_weights(*self.make_batch())
        for example, target, old in zip(output, [3, 3, 0, 0, 2, 2], [0, 0, 3, 3, 1, 1], strict=True):
            for q, w, logits in zip(example[3], example[5].tolist(), example[6].tolist(), strict=True):
                self.assertEqual(w, 1 if q["row"] == target else 2 if q["row"] == old else .5)
                self.assertEqual(logits, [q["row"], q["order"]])

    def test_wrong_question_or_moving_destination_weight_is_rejected(self):
        from experiments.relay_distillation import row_priority_native as native
        plain, units, vectors, screen = self.make_batch()
        vectors["x0:0:set0:set3"] = [1, .5, .5, 2]
        with self.assertRaises(ValueError):
            native.attach_weights(plain, units, vectors, screen)
        plain, units, vectors, screen = self.make_batch()
        screen["x1", "set3", "set0"][0]["prompt_sha256"] = "wrong question"
        with self.assertRaises(ValueError):
            native.attach_weights(plain, units, vectors, screen)

    def test_equal_weights_reproduce_all_four_original_updates(self):
        import torch
        from experiments.relay_distillation import edit_learning_native as original
        from experiments.relay_distillation import row_priority_native as native

        fixed = torch.arange(8, device="cpu", dtype=torch.float32)
        signs = torch.tensor([1., 1., -1., -1., 1., -1., 1., -1.], device="cpu")
        weights = torch.tensor([2., 2., .5, .5, .5, .5, 1., 1.], device="cpu")

        def forward(host, gain, prompts):
            a = fixed*.25 * gain.flatten()[:8]
            return torch.stack([a, torch.zeros_like(a)], 1)

        ref = SimpleNamespace(depth=1, device="cpu")
        expected = forward(None, torch.ones_like(fixed), None)
        host = SimpleNamespace(reference=ref, read=lambda state, prompts: (expected, None))
        raw = (None, None, None, [{"text": str(i)} for i in range(8)], signs)
        with ExitStack() as context:
            for module in (native, original):
                context.enter_context(patch.object(module, "patch", lambda a, b, gain, idx: gain))
                context.enter_context(patch.object(module, "as_cpu", lambda x: x))
                context.enter_context(patch.object(module, "answer_logits", forward))
            old = original.train(host, [raw], "layerwise", updates=4)
            uniform = native.train(host, [(*raw, torch.ones_like(weights), expected)])
            self.assertEqual(old, uniform)
            emphasis = native.train(host, [(*raw, weights, expected)])
            terms = torch.nn.functional.softplus(1 - signs * fixed*.25)
            self.assertAlmostEqual(emphasis[0]["loss_before"], float((weights * terms).mean()))
            self.assertNotEqual(emphasis[0]["grad_norm"], uniform[0]["grad_norm"])
            with self.assertRaises(ValueError):
                native.train(host, [(*raw, weights, 1 + expected)])


if __name__ == "__main__":
    unittest.main()
