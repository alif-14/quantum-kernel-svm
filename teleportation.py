from math import pi
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler

qc = QuantumCircuit(3, 1)

# 1. The state to send, on qubit 0
qc.ry(pi / 3, 0)
qc.barrier()

# 2. A Bell pair shared by qubits 1 and 2
qc.h(1)
qc.cx(1, 2)
qc.barrier()

# 3. Alice combines her state with her half of the pair
qc.cx(0, 1)
qc.h(0)
qc.barrier()

# 4. Bob's corrections
qc.cx(1, 2)
qc.cz(0, 2)
qc.barrier()

# 5. Check: undo the preparation on qubit 2
qc.ry(-pi / 3, 2)
qc.measure(2, 0)

print(qc.draw())
result = StatevectorSampler(seed=42).run([qc], shots=1000).result()
print(result[0].data.c.get_counts())