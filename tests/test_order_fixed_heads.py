import numpy as np

from experiments.relay_distillation import order_fixed_heads as fixed
from experiments.relay_distillation import paired_boundary_probe as previous


def test_export_recovers_out_of_sample_dual_scores_with_constant_blocks():
    rng = np.random.default_rng(71)
    x = rng.normal(size=(10, *fixed.FEATURE_SHAPE)).astype(np.float32)
    x[:, 0, 1] = 2
    labels = np.asarray([
        [-1, -1, 1], [1, 1, 1], [1, -1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, 1, 1],
    ])
    w, bias = fixed.fit_affine(x[:6], labels)
    out = x.reshape(10, -1).astype(np.float64) @ w.T + bias
    pieces = x.reshape(10, 8, -1).astype(np.float64).transpose(1, 0, 2)
    blocks = [(piece @ piece.T, piece.shape[1]) for piece in pieces]
    for h in range(3):
        dual = previous.ridge_scores(blocks, list(range(6)), labels[:, h])
        np.testing.assert_allclose(out[:, h], dual, rtol=0.0, atol=1e-9)


def test_affine_constant_training_features_return_the_training_mean():
    x = np.ones((5, *fixed.FEATURE_SHAPE), dtype=np.float32)
    target = np.array([[1,-1,-1], [-1,1,1], [1,-1,-1], [-1,1,1], [1,-1,1]])
    w, b = fixed.fit_affine(x, target)
    assert not w.any()
    np.testing.assert_array_equal(b, target.mean(axis=0))
