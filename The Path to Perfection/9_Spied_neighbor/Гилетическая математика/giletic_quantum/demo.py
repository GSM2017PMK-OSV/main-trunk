from giletic import QuantumComputer, QuantumPath

paths = [
    QuantumPath((1, 1, 1)),
    QuantumPath((1, 1, -1)),
    QuantumPath((1, -1, 1)),
]

qc = QuantumComputer(paths)
qc.prepare_uniform()

(qc.state.summary())

qc.(target_value=1)

(qc.state.summary())
