from math import isqrt
from qiskit.quantum_info import SparsePauliOp


def _build_hamiltonian_from_edges(n_qubits, edges, a, b, c):
    """Build the Heisenberg Hamiltonian using the supplied interaction edges."""
    terms = []

    for i, j in edges:
        terms.append(("XX", [i, j], a))
        terms.append(("YY", [i, j], b))
        terms.append(("ZZ", [i, j], c))

    return SparsePauliOp.from_sparse_list(
        terms,
        num_qubits=n_qubits
    )


def build_hamiltonian_1d(n_qubits, a, b, c):
    """
    Build the Heisenberg Hamiltonian for an open 1D chain, with nearest-
    neigbor interactions and no periodic wraparound.

    Args:
        n_qubits: Number of qubits in the chain
        a: XX interaction coefficient
        b: YY interaction coefficient
        c: ZZ interaction coefficient

    Returns:
        SparsePauliOp: Hamiltonian operator
    """
    edges = [(i, i + 1) for i in range(n_qubits - 1)]
    return _build_hamiltonian_from_edges(n_qubits, edges, a, b, c)


def build_hamiltonian_2d(n_qubits, a, b, c):
    """
    Build the Heisenberg Hamiltonian for an open square lattice, with 
    horizontal and vertical nearest-neighbor interactions and no periodic 
    wraparound.

    Args:
        n_qubits: Number of qubits; must be a positive perfect square
        a: XX interaction coefficient
        b: YY interaction coefficient
        c: ZZ interaction coefficient

    Returns:
        SparsePauliOp: Hamiltonian operator

    Raises:
        ValueError: If n_qubits is not a positive perfect square
    """
    if n_qubits < 1:
        raise ValueError("n_qubits must be a positive perfect square")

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

    return _build_hamiltonian_from_edges(n_qubits, edges, a, b, c)
