from functools import lru_cache
from math import pi

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def feature_map(a, b):
    """Encode one point (a, b) as a 2-qubit circuit."""
    qc = QuantumCircuit(2)
    for _ in range(2):
        qc.h([0, 1])
        qc.p(2 * a, 0)
        qc.p(2 * b, 1)
        # Entangle: a phase that depends on both features
        qc.cx(0, 1)
        qc.p(2 * (pi - a) * (pi - b), 1)
        qc.cx(0, 1)
    return qc


@lru_cache(maxsize=None)
def state(a, b):
    """Simulate each point only once."""
    return Statevector(feature_map(a, b)).data


def quantum_kernel(A, B, scale=1.0):
    states_a = np.array([state(a, b) for a, b in (A * scale).tolist()])
    states_b = np.array([state(a, b) for a, b in (B * scale).tolist()])
    return np.abs(states_a.conj() @ states_b.T) ** 2


if __name__ == "__main__":
    print(feature_map(0.5, 1.0).draw())
    points = np.array([[0.0, 0.0], [0.1, 0.0], [1.0, 1.0]])
    print(quantum_kernel(points, points, scale=0.2).round(3))