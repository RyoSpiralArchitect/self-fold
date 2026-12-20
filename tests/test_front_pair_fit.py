import numpy as np

from experiments.relay_distillation import front_pair_fit as fit


def test_paired_and_unpaired_duals_match_direct_primal_with_unseen_states():
    rng = np.random.default_rng(913)
    samples = rng.normal(size=(14, 3, 5))
    samples[:, 1] = 2
    train = np.array([11, 4, 7, 1, 0, 8])
    y = np.array([-1, -1, 1, 1, 1, 1])
    blocks = [(x @ x.T, x.shape[1]) for x in samples.transpose(1, 0, 2)]
    k, variance = fit.training_kernel(blocks, train)
    centered = samples - samples[train].mean(axis=0)
    x = (centered / np.sqrt(variance)[None, :, None]).reshape(len(samples), -1)
    z = x[train]
    diff = z[::2] - z[1::2]
    for gamma in (0, 1):
        actual, _, _, ridge = fit.paired_solution(k, train, y, gamma)
        system = z.T @ z + (2*gamma) * (diff.T @ diff) + ridge * np.eye(z.shape[1])
        expected = x @ np.linalg.solve(system, z.T @ (y - y.mean())) + y.mean()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
