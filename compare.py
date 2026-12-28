from functools import partial

import numpy as np
from joblib import Parallel, delayed
from sklearn.datasets import make_moons
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from quantum_kernel import quantum_kernel, state

# Same tuning effort for both: 5 values of C x 6 kernel settings
C = [0.1, 1, 10, 100, 1000]
SCALES = [0.05, 0.1, 0.2, 0.5, 1, 2]
GRIDS = {
    "classical": {"svc__C": C, "svc__gamma": [0.1, 0.3, 1, 3, 10, 30]},
    "quantum": {
        "svc__C": C,
        "svc__kernel": [partial(quantum_kernel, scale=s) for s in SCALES],
    },
}


def moons(seed):
    return make_moons(n_samples=200, noise=0.3, random_state=seed)


def quantum_made(seed):
    """Random points, labelled by measuring their own quantum state."""
    rng = np.random.default_rng(seed)
    # A random measurement whose outcomes are +1 or -1
    m = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    v, _ = np.linalg.qr(m)
    observable = v @ np.diag([1, -1, -1, 1]) @ v.conj().T

    X, y = [], []
    while len(X) < 200:
        point = rng.uniform(-np.sqrt(3), np.sqrt(3), size=2)
        s = state(*point.tolist())
        value = (s.conj() @ observable @ s).real
        label = int(value > 0)
        # Skip unclear points, and keep 100 of each class
        if abs(value) > 0.3 and y.count(label) < 100:
            X.append(point)
            y.append(label)
    return np.array(X), np.array(y)


def run(dataset, seed):
    X, y = dataset(seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=seed
    )
    scores = []
    for grid in GRIDS.values():
        model = make_pipeline(StandardScaler(), SVC())
        search = GridSearchCV(model, grid, cv=5).fit(X_train, y_train)
        scores.append(search.score(X_test, y_test))
    return scores


if __name__ == "__main__":
    for dataset in (moons, quantum_made):
        results = Parallel(n_jobs=3)(
            delayed(run)(dataset, seed) for seed in range(10)
        )
        classical, quantum = np.array(results).T
        diff = quantum - classical
        print(dataset.__name__)
        for name, s in [("classical", classical), ("quantum", quantum), ("difference", diff)]:
            print(f"  {name:10} {s.mean():+.3f}, std {s.std(ddof=1):.3f}")
        print(f"  quantum better on {(diff > 0).sum()}, tied on {(diff == 0).sum()}")