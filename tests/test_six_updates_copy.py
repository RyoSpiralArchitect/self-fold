"""CPU coverage for the signed-zero recovery. Also run explicitly on the native GPU."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "Optional tensor packages")
class CorrectedSplice(unittest.TestCase):
    def test_hash_and_gradient(self):
        import torch
        from provenance.six_updates_20261222 import unit_copy as exact

        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                old = torch.tensor([-2., 2., 3., -4., -1., 1.], dtype=torch.bfloat16, device=device)
                old = old.view(1, 1, 6, 1)
                src = old.new_tensor([-0., -0., 0., 2.]).view(1, 1, 4, 1)
                indices = torch.tensor([0, 1, 3, 5], device=device)
                recipient = exact.base.FullSnapshot(((old, old),), 414)
                ref = old.index_copy(-2, indices, src)

                def run(fn, scales):
                    gain = torch.tensor(scales, dtype=torch.float32, device=device, requires_grad=True)
                    state = fn(recipient, ((src, src),), gain, indices)
                    value = state.layers[0][0]
                    value.float().sum().backward()
                    return value.view(torch.int16), gain.grad

                for scales in ([1.], [1., 1., 0.1, 1.4], [0., 2.3, 0.9, 0.0]):
                    before, g = run(exact.ORIGINAL, scales)
                    after, h = run(exact.exact_patch, scales)
                    self.assertTrue(torch.equal(g, h))
                    self.assertNotEqual(float(h.abs().sum()), 0)
                    if scales == [1.]:
                        self.assertFalse(torch.equal(before, ref.view(torch.int16)))
                        self.assertTrue(torch.equal(after, ref.view(torch.int16)))
                    if 1. not in scales:
                        self.assertTrue(torch.equal(before, after))
                    self.assertTrue(torch.equal(before.view(torch.bfloat16), after.view(torch.bfloat16)))

    def test_sign_fix_is_local_and_has_identity_gradient(self):
        import torch
        from provenance.six_updates_20261222.unit_copy import restore_zero

        x = torch.tensor([0., 0., -0., 0., 1., 0.], requires_grad=True)
        s = torch.tensor([-0., 0., -0., -0., -0., -2.])
        out = restore_zero(x, s, torch.tensor([1., 1., 1., .99, 1., 1.]))
        self.assertEqual(torch.signbit(out).tolist(), [True, False, True, False, False, False])
        self.assertTrue(torch.equal(x, out))
        out.sum().backward()
        self.assertTrue(torch.equal(x.grad, torch.ones_like(x)))
