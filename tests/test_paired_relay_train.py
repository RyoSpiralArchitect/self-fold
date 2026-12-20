from types import SimpleNamespace

import pytest
import torch

from experiments.relay_distillation import paired_train as trainer


def example():
    with torch.device("cpu"):
        torch.manual_seed(23)
        entry = trainer.schedule()[0]
        sign = torch.ones(2, 6, 8)
        for target in range(4):
            sign[:, target + 2, 2 * target : 2 * target + 2] = torch.tensor(
                [[1, -1], [-1, 1]]
            )
        teacher = torch.stack([sign, -sign], dim=-1)
        student = torch.randn(2, 6, 8, 2, requires_grad=True)
    return entry, sign, teacher, student


def test_pair_loss_support_preservation_and_scheduled_gradient():
    with torch.device("cpu"):
        entry, sign, teacher, ab = example()
        teacher[1, 2, 1] = 0  # A single teacher tie excludes the whole set0 unit.
        for arm in trainer.ARMS:
            value, info = trainer.objective(ab, teacher, sign, entry, arm)
            assert info["eligible"] == [False, True, True, True]
            (grad,) = torch.autograd.grad(value, ab)
            assert grad[:, 2, :2].abs().sum() == 0
            assert grad[:, 3, 2:4].abs().sum() > 0
            selected = torch.zeros_like(grad, dtype=torch.bool)
            for i, (_, rows, _) in enumerate(trainer.groups(entry)):
                for row in rows:
                    selected[:, i, row * 2 : row * 2 + 2] = True
            assert not torch.any(grad[~selected] != 0)
        for target in range(4):
            teacher[:, 2 + target, 2 * target : 2 * target + 2] = 0
        first, info = trainer.objective(ab, teacher, sign, entry, "independent")
        second, other = trainer.objective(ab, teacher, sign, entry, "paired")
        assert info["target_loss"] == other["target_loss"] == 0
        assert torch.equal(first, second)
        assert first > 0


def test_gap_loss_changes_coupling_and_half_stage_scaling():
    with torch.device("cpu"):
        entry, sign, teacher, _ = example()
        # All native margins = 0, so both objectives have the same target value.
        flat = torch.zeros_like(teacher, requires_grad=True)
        first, details = trainer.objective(flat, teacher, sign, entry, "independent")
        second, _ = trainer.objective(flat, teacher, sign, entry, "paired")
        assert first.item() == pytest.approx(second.item())
        assert details["target_loss"] == pytest.approx(
            4
            * trainer.UPDATES
            / 272
            * (0.5 * torch.nn.functional.softplus(torch.tensor(1.0)).item() + 0.25)
        )
        # Donor 1 now has a strong correct answer; donor 0's unchanged logit
        # receives a different derivative only when coupled to donor 1.
        shifted = flat.detach().clone()
        shifted[1, 2, 0, 1] = 7.0
        shifted.requires_grad_(True)
        for arm in trainer.ARMS:
            x, _ = trainer.objective(flat, teacher, sign, entry, arm)
            y, _ = trainer.objective(shifted, teacher, sign, entry, arm)
            (grad_x,) = torch.autograd.grad(x, flat)
            (grad_y,) = torch.autograd.grad(y, shifted)
            same = torch.equal(grad_x[0, 2, 0], grad_y[0, 2, 0])
            assert same == (arm == "independent")


def test_independent_minus_paired_equals_clipped_teacher_center_penalty():
    with torch.device("cpu"):
        entry, sign, teacher, ab = example()
        teacher[0, 2, 0, 0] = (
            25  # this supported desired margin must be capped at eight
        )
        i, _ = trainer.objective(ab, teacher, sign, entry, "independent")
        p, details = trainer.objective(ab, teacher, sign, entry, "paired")
        assert details["target_margins"][0]["teacher0_correct_margins"][0] == 8
        expected = 0.0
        for j in range(4):
            t = details["target_margins"][j]
            a, b, u, v = [
                torch.tensor(t[k])
                for k in (
                    "donor0_correct_margins",
                    "donor1_correct_margins",
                    "teacher0_correct_margins",
                    "teacher1_correct_margins",
                )
            ]
            center_error = (a - u - b + v) / 2
            expected += float(center_error.square().mean()) / (4 * trainer.TARGET_SCALE)
        assert float((i - p).detach()) == pytest.approx(
            expected * 0.5 * trainer.UPDATES / trainer.SUPPORTED_TARGETS, abs=1e-6
        )


def test_streamed_pair_gradient_matches_direct_graph():
    class Host:
        def __init__(self):
            self.offsets = torch.nn.Parameter(torch.tensor([0.2, -0.3]))

        def state(self, h):
            return SimpleNamespace(
                h=h, layers=((torch.zeros(1, 1, 8, 1), torch.zeros(1, 1, 8, 1)),)
            )

        def capture(self, source):
            return self.state(self.offsets * source)

        def update(self, state, instruction):
            index = list(trainer.OPERATIONS.values()).index(instruction)
            return self.state((state.h + self.offsets * (index + 1) / 6).tanh())

        def read(self, state, qs):
            return torch.stack([state.h * q for q in qs]), None

    with torch.device("cpu"):
        host = Host()
        qs = list(range(1, 9))
        sources = (2, -1)
        entry, sign, teacher, _ = example()
        for arm in trainer.ARMS:
            host.offsets.grad = None
            direct = torch.stack(
                [
                    torch.stack(
                        [
                            host.read(s, qs)[0]
                            for _, s in trainer.trace_states(host, src)
                        ]
                    )
                    for src in sources
                ]
            )
            direct_loss, _ = trainer.objective(direct, teacher, sign, entry, arm)
            (expected,) = torch.autograd.grad(direct_loss, host.offsets)
            ab = trainer.detached_scores(host, qs, sources).requires_grad_(True)
            detached_loss, _ = trainer.objective(ab, teacher, sign, entry, arm)
            (grad,) = torch.autograd.grad(detached_loss, ab)
            trainer.propagate(host, qs, sources, ab.detach(), grad)
            torch.testing.assert_close(host.offsets.grad, expected)
