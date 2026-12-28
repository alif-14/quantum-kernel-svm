from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler

rounds = 1

qc = QuantumCircuit(2)
qc.h([0, 1])            # all four answers, equally likely

for _ in range(rounds):
    # Oracle: flip the sign of 11
    qc.barrier()
    qc.cz(0, 1)
    qc.barrier()

    # Oracle: flip the sign of 01
    # qc.barrier()
    # qc.x(1)
    # qc.cz(0, 1)
    # qc.x(1)
    # qc.barrier()

    # Diffusion: turn that sign into a higher probability
    qc.h([0, 1])
    qc.x([0, 1])
    qc.cz(0, 1)
    qc.x([0, 1])
    qc.h([0, 1])

qc.measure_all()

print(qc.draw())
result = StatevectorSampler(seed=42).run([qc], shots=1000).result()
print(result[0].data.meas.get_counts())
