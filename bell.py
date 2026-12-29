from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler

qc = QuantumCircuit(2)
# Try it: the two qubits always give different results (01 or 10)
# qc.x(1)
qc.h(0)
qc.cx(0, 1)
# Try both: the results still match, unlike the ordinary coins below
# qc.h(0)
# qc.h(1)
qc.measure_all()

print(qc.draw())

sampler = StatevectorSampler(seed=42)
result = sampler.run([qc], shots=1000).result()
print(result[0].data.meas.get_counts())


for bit in (0, 1):
    coins = QuantumCircuit(2)
    if bit:
        coins.x([0, 1])      # start in 11 instead of 00
    coins.h([0, 1])
    coins.measure_all()
    counts = sampler.run([coins], shots=1000).result()[0].data.meas.get_counts()
    print(bit, counts)