from math import isqrt
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector


def build_ansatz_1d(n_qubits, depth):
    """
    Build a nested hardware-efficient ansatz for an open 1D chain.
    Each layer applies RX and RY rotations to every qubit, followed by
    a parameterized RZZ gate on every nearest-neighbor bond.

    Args:
        n_qubits: Number of qubits
        depth: Number of rotation-entanglement layers

    Returns:
        circuit: Parameterized QuantumCircuit
        theta: ParameterVector of circuit parameters
    """
    if n_qubits < 1:
        raise ValueError("n_qubits must be at least 1")
    if depth < 1:
        raise ValueError("depth must be at least 1")

    parameters_per_layer = 2 * n_qubits + n_qubits - 1
    theta = ParameterVector("theta", parameters_per_layer * depth)

    circuit = QuantumCircuit(n_qubits)
    parameter_index = 0

    for _ in range(depth):
        for qubit in range(n_qubits):
            circuit.rx(theta[parameter_index], qubit)
            parameter_index += 1

            circuit.ry(theta[parameter_index], qubit)
            parameter_index += 1

        for qubit in range(n_qubits - 1):
            circuit.rzz(theta[parameter_index], qubit, qubit + 1)
            parameter_index += 1

    return circuit, theta


def build_ansatz_2d(n_qubits, depth):
    """
    Build a nested hardware-efficient ansatz for an open square lattice.
    Each layer applies RX and RY rotations to every qubit, followed by a 
    parameterized RZZ gate on every horizontal and vertical nearest-neighbor bond. 
    There are no diagonal or periodic wraparound bonds.

    Args:
        n_qubits: Number of qubits; must be a positive perfect square
        depth: Number of rotation-entanglement layers

    Returns:
        circuit: Parameterized QuantumCircuit
        theta: ParameterVector of circuit parameters
    """
    if n_qubits < 1:
        raise ValueError("n_qubits must be a positive perfect square")
    if depth < 1:
        raise ValueError("depth must be at least 1")

    side_length = isqrt(n_qubits)
    if side_length * side_length != n_qubits:
        raise ValueError("n_qubits must be a positive perfect square")

    edges = []
    for row in range(side_length):
        for column in range(side_length):
            qubit = row * side_length + column

            if column + 1 < side_length:
                edges.append((qubit, qubit + 1))

            if row + 1 < side_length:
                edges.append((qubit, qubit + side_length))

    parameters_per_layer = 2 * n_qubits + len(edges)
    theta = ParameterVector("theta", parameters_per_layer * depth)

    circuit = QuantumCircuit(n_qubits)
    parameter_index = 0

    for _ in range(depth):
        for qubit in range(n_qubits):
            circuit.rx(theta[parameter_index], qubit)
            parameter_index += 1

            circuit.ry(theta[parameter_index], qubit)
            parameter_index += 1

        for qubit_a, qubit_b in edges:
            circuit.rzz(theta[parameter_index], qubit_a, qubit_b)
            parameter_index += 1

    return circuit, theta
