from math import isqrt
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector


def _validate_depth(depth):
    if depth < 1:
        raise ValueError("depth must be at least 1")


def _square_lattice_edges(n_qubits):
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

    return edges, side_length


def _edge_groups_1d(n_qubits):
    if n_qubits < 2:
        raise ValueError("n_qubits must be at least 2")

    even_bonds = [
        (i, i + 1)
        for i in range(0, n_qubits - 1, 2)
    ]
    odd_bonds = [
        (i, i + 1)
        for i in range(1, n_qubits - 1, 2)
    ]

    return [group for group in (even_bonds, odd_bonds) if group]


def _edge_groups_2d(n_qubits):
    edges, side_length = _square_lattice_edges(n_qubits)

    groups = []

    for parity in (0, 1):
        horizontal = [
            (row * side_length + column,
             row * side_length + column + 1)
            for row in range(side_length)
            for column in range(side_length - 1)
            if column % 2 == parity
        ]
        if horizontal:
            groups.append(horizontal)

    for parity in (0, 1):
        vertical = [
            (row * side_length + column,
             (row + 1) * side_length + column)
            for row in range(side_length - 1)
            for column in range(side_length)
            if row % 2 == parity
        ]
        if vertical:
            groups.append(vertical)

    return groups, side_length


def _prepare_singlet(circuit, qubit_a, qubit_b):
    """Prepare (|01> - |10>) / sqrt(2) on a pair of qubits."""
    circuit.x(qubit_b)
    circuit.h(qubit_a)
    circuit.z(qubit_a)
    circuit.cx(qubit_a, qubit_b)


def _build_dimer_initial_state(circuit, pairs):
    paired_qubits = set()

    for qubit_a, qubit_b in pairs:
        _prepare_singlet(circuit, qubit_a, qubit_b)
        paired_qubits.update((qubit_a, qubit_b))

    # Any unpaired qubits remain in |0>.


def _build_hamiltonian_variational_ansatz(
    n_qubits,
    edge_groups,
    depth,
    a, b, c,
    dimer_pairs,
):
    if depth < 1:
        raise ValueError("depth must be at least 1")
    if not edge_groups:
        raise ValueError("The lattice must contain at least one bond")

    parameters_per_layer = 3 * len(edge_groups)
    theta = ParameterVector(
        "theta_hva",
        parameters_per_layer * depth,
    )
    circuit = QuantumCircuit(n_qubits)

    _build_dimer_initial_state(circuit, dimer_pairs)

    axes = (
        ("rxx", a),
        ("ryy", b),
        ("rzz", c),
    )

    for layer in range(depth):
        for group_index, bonds in enumerate(edge_groups):
            for axis_index, (gate_name, coupling) in enumerate(axes):
                parameter_index = (
                    layer * parameters_per_layer
                    + 3 * group_index
                    + axis_index
                )
                angle = 2 * coupling * theta[parameter_index]
                gate = getattr(circuit, gate_name)

                for qubit_a, qubit_b in bonds:
                    gate(angle, qubit_a, qubit_b)

    return circuit, theta


def build_ansatz_1d(n_qubits, depth, a=1.0, b=1.0, c=1.0):
    """
    Build an XYZ Hamiltonian variational ansatz on an open 1D chain.

    Bonds are split into even and odd groups. Each group has independent
    shared XX, YY, and ZZ parameters per layer. The initial state is a
    product of singlets on even bonds, with any leftover qubit in |0>.

    Args:
        n_qubits: Number of qubits.
        depth: Number of rotation-entanglement layers.
        a: Coupling strength for XX interactions.
        b: Coupling strength for YY interactions.
        c: Coupling strength for ZZ interactions.

    Returns:
        A tuple containing the parameterized QuantumCircuit and its
        ParameterVector.
    """
    edge_groups = _edge_groups_1d(n_qubits)
    dimer_pairs = [
        (i, i + 1)
        for i in range(0, n_qubits - 1, 2)
    ]

    return _build_hamiltonian_variational_ansatz(
        n_qubits=n_qubits,
        edge_groups=edge_groups,
        depth=depth,
        a=a, b=b, c=c,
        dimer_pairs=dimer_pairs,
    )


def build_ansatz_2d(n_qubits, depth, a=1.0, b=1.0, c=1.0):
    """
    Build an XYZ Hamiltonian variational ansatz on an open square lattice.

    Bonds are split into horizontal-even, horizontal-odd, vertical-even,
    and vertical-odd groups. Each group has independent shared XX, YY, and
    ZZ parameters per layer. The initial state is a product of singlets
    using a nearest-neighbor matching, with any leftover qubits in |0>.

    Args:
        n_qubits: Number of qubits.
        depth: Number of rotation-entanglement layers.
        a: Coupling strength for XX interactions.
        b: Coupling strength for YY interactions.
        c: Coupling strength for ZZ interactions.

    Returns:
        A tuple containing the parameterized QuantumCircuit and its
        ParameterVector.
    """
    edge_groups, side_length = _edge_groups_2d(n_qubits)

    # Pair horizontally across each row. If the side length is odd, pair
    # the leftover qubits in the final column vertically.
    dimer_pairs = []

    for row in range(side_length):
        for column in range(0, side_length - 1, 2):
            dimer_pairs.append((
                row * side_length + column,
                row * side_length + column + 1,
            ))

    if side_length % 2 == 1:
        last_column = side_length - 1
        for row in range(0, side_length - 1, 2):
            dimer_pairs.append((
                row * side_length + last_column,
                (row + 1) * side_length + last_column,
            ))

    return _build_hamiltonian_variational_ansatz(
        n_qubits=n_qubits,
        edge_groups=edge_groups,
        depth=depth,
        a=a, b=b, c=c,
        dimer_pairs=dimer_pairs,
    )


def build_hardware_efficient_ansatz_1d(n_qubits, depth):
    """
    Build the previous hardware-efficient ansatz for an open 1D chain.

    Each layer applies RX and RY rotations to every qubit, followed by a
    parameterized RZZ gate on every nearest-neighbor bond.

    Args:
        n_qubits: Number of qubits.
        depth: Number of rotation-entanglement layers.

    Returns:
        A tuple containing the parameterized QuantumCircuit and its
        ParameterVector.
    """
    if n_qubits < 1:
        raise ValueError("n_qubits must be at least 1")
    _validate_depth(depth)

    parameters_per_layer = 2 * n_qubits + n_qubits - 1
    theta = ParameterVector("theta_hw", parameters_per_layer * depth)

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


def build_hardware_efficient_ansatz_2d(n_qubits, depth):
    """
    Build the previous hardware-efficient ansatz for an open square lattice.

    Each layer applies RX and RY rotations to every qubit, followed by a
    parameterized RZZ gate on every horizontal and vertical nearest-neighbor
    bond. There are no diagonal or periodic wraparound bonds.

    Args:
        n_qubits: Number of qubits; must be a positive perfect square.
        depth: Number of rotation-entanglement layers.

    Returns:
        A tuple containing the parameterized QuantumCircuit and its
        ParameterVector.
    """
    _validate_depth(depth)
    edges, _ = _square_lattice_edges(n_qubits)

    parameters_per_layer = 2 * n_qubits + len(edges)
    theta = ParameterVector("theta_hw", parameters_per_layer * depth)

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
