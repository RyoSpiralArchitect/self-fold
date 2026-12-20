"""Compare split optimization against continuous training with the previous uniform objective."""

from contextlib import ExitStack
from importlib.util import find_spec
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "Optional native dependencies")
class Continuation(unittest.TestCase):
    def test_equal_trajectory_after_reloading(self):
        import torch
        from experiments.relay_distillation import allocation_native as current
        from experiments.relay_distillation import row_priority_native as previous

        def forward(host, gain, prompts):
            z = gain.reshape(-1, 8)
            a = z.mean(0) * torch.linspace(-1., 1., 8)
            return torch.stack([a, -a], 1)

        expected = forward(None, torch.ones((42, 2, 4)), None)
        host = SimpleNamespace(reference=SimpleNamespace(device="cpu", depth=42),
                               read=lambda state, prompts: (expected, None))
        raw = (None, None, None, [dict(text=str(i)) for i in range(8)])
        signs = torch.tensor([1., 1., -1., 1., 1., -1., -1., 1.])
        examples = [(*raw, signs, torch.ones(8), expected)]*2
        with ExitStack() as context:
            for module in (current, previous):
                context.enter_context(patch.object(module, "patch", lambda a, b, x, i: x))
                context.enter_context(patch.object(module, "as_cpu", lambda x: x))
                context.enter_context(patch.object(module, "answer_logits", forward))
            old = previous.train(host, examples)
            continuous = current.train(host, examples, None, 4)
            self.assertEqual(old, [{key: entry[key] for key in old[0]} for entry in continuous])
            for cuts in ((1, 4), (1, 2, 4)):
                parent, segments = None, []
                for stop in cuts:
                    segments += current.train(host, examples, parent, stop)
                    parent = json.loads(json.dumps(segments[-1]))
                self.assertEqual(segments, continuous)
            with self.assertRaises(ValueError):
                current.train(host, [(*raw, signs, torch.ones(8), expected+1)], None, 1)
            bad = dict(continuous[0], adam_step=3)
            with self.assertRaises(ValueError):
                current.resume("cpu", bad)


if __name__ == "__main__":
    unittest.main()
