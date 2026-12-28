import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from compare import GRIDS, quantum_made
from quantum_kernel import feature_map, quantum_kernel

POINTS = np.random.default_rng(0).normal(size=(10, 2))


def test_kernel_is_valid():
    """An SVM needs a symmetric kernel with no negative eigenvalues."""
    K = quantum_kernel(POINTS, POINTS, scale=0.5)
    assert np.allclose(np.diag(K), 1)
    assert np.allclose(K, K.T)
    assert np.linalg.eigvalsh(K).min() > -1e-10


def test_kernel_matches_circuit():
    """Running x forwards then z backwards gives 00 with probability K(x, z)."""
    x, z = POINTS[0], POINTS[1]
    circuit = feature_map(*x).compose(feature_map(*z).inverse())
    probability = Statevector(circuit).probabilities()[0]
    K = quantum_kernel(POINTS[:1], POINTS[1:2])
    assert K[0, 0] == pytest.approx(probability)


def test_zero_scale_makes_all_points_identical():
    assert np.allclose(quantum_kernel(POINTS, POINTS, scale=0), 1)


def test_quantum_made_is_balanced_and_repeatable():
    X, y = quantum_made(seed=0)
    X_again, y_again = quantum_made(seed=0)
    assert X.shape == (200, 2)
    assert y.sum() == 100
    assert np.array_equal(X, X_again) and np.array_equal(y, y_again)


def test_both_models_get_the_same_tuning_effort():
    sizes = {np.prod([len(v) for v in grid.values()]) for grid in GRIDS.values()}
    assert len(sizes) == 1
