# Quantum kernel vs classical SVM

Does a quantum kernel help a support vector machine (SVM) on small datasets?
This project compares a 2-qubit quantum kernel, simulated with Qiskit, with a
classical RBF kernel. Both get the same data, splits and tuning effort.

**Result: no clear winner on either dataset.**

| Dataset | Classical | Quantum | Difference | Quantum better on |
|---|---|---|---|---|
| Two moons | 0.883 | 0.867 | -0.017 ± 0.036 | 4 of 10 seeds |
| Quantum-made | 0.878 | 0.897 | +0.018 ± 0.062 | 7 of 10 seeds, 1 tie |

Mean test accuracy over 10 seeds; ± is the standard deviation across seeds.

## How it works

Each data point is encoded as a 2-qubit state. The similarity of two points is
the overlap of their states, `K(x, z) = |<φ(x)|φ(z)>|²`, and a standard SVM
uses it in place of the RBF kernel.

- **Two moons** is a common toy dataset: two noisy, interlocking curves. RBF
  kernels usually handle it well.
- **Quantum-made** is built to suit the quantum kernel: its labels come from a
  measurement on the same quantum states. It is a best case, not a realistic
  one.

For each seed, 70% of the 200 points are used for training. Both models are
tuned on them by 5-fold cross-validation over 30 settings. The test points are
only used for the final score.

## Run it

Tested with Python 3.14.

```bash
git clone https://github.com/alif-14/quantum-kernel-svm.git
cd quantum-kernel-svm
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python compare.py      # about a minute
.venv/bin/python -m pytest
```

Example output:

```
moons
  classical  +0.883, std 0.037
  quantum    +0.867, std 0.031
  difference -0.017, std 0.036
  quantum better on 4, tied on 0
```

## Files

- `compare.py`: the experiment
- `quantum_kernel.py`: the feature map and the kernel
- `classical.py`: a first classical baseline, with a smaller tuning grid
- `bell.py`, `teleportation.py`, `grover.py`: short warm-up circuits

## Limitations

- Everything runs on an ideal simulator, with no hardware noise. Two qubits are
  easy to simulate, so this says nothing about quantum speedup.
- Ten seeds and 60 test points per seed are too few to detect small
  differences.
- Some of the best settings were at the edge of the tuning grid, for both
  models, so a wider search could change the scores slightly.
- Only one quantum feature map was tried.
