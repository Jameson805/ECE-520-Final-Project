import numpy as np
import csv
from datetime import datetime
from pathlib import Path
import time

from hamiltonian import build_hamiltonian_1d, build_hamiltonian_2d
from ansatz import (
    build_ansatz_1d,
    build_ansatz_2d,
    build_hardware_efficient_ansatz_1d,
    build_hardware_efficient_ansatz_2d
)
from exact import exact_ground_energy
from vqe import run_vqe


def run_single_experiment(
    n_qubits,
    a,
    b,
    c,
    depth,
    seed=64,
    maxiter=10000,
    dimension="1d",
    ansatz_type="hardware_efficient"
):
    """
    Run one VQE experiment and compare its result against exact
    diagonalization.

    Args:
        n_qubits: Number of qubits
        a, b, c: Hamiltonian coupling coefficients
        depth: Ansatz circuit depth
        seed: Random seed for parameter initialization
        maxiter: Maximum optimizer iterations/evaluations
        dimension: System topology, either "1d" or "2d"
        ansatz_type: Type of ansatz to use, either "hardware_efficient" or "hamiltonian_variational"
    Returns:
        Dictionary containing configuration and experimental results
    """
    if dimension == "1d":
        hamiltonian = build_hamiltonian_1d(n_qubits, a, b, c)
        builders = {
            "hardware_efficient": build_hardware_efficient_ansatz_1d,
            "hamiltonian_variational": build_ansatz_1d,
        }
    elif dimension == "2d":
        hamiltonian = build_hamiltonian_2d(n_qubits, a, b, c)
        builders = {
            "hardware_efficient": build_hardware_efficient_ansatz_2d,
            "hamiltonian_variational": build_ansatz_2d,
        }
    else:
        raise ValueError("dimension must be '1d' or '2d'")

    if ansatz_type not in builders:
        raise ValueError(
            "ansatz_type must be 'hardware_efficient' or "
            "'hamiltonian_variational'"
        )

    if ansatz_type == "hamiltonian_variational":
        circuit, theta = builders[ansatz_type](
            n_qubits, depth, a, b, c
        )
    else:
        circuit, theta = builders[ansatz_type](n_qubits, depth)

    exact_energy = exact_ground_energy(hamiltonian)

    rng = np.random.default_rng(seed)
    if ansatz_type == "hamiltonian_variational":
        initial_parameters = rng.uniform(
            -0.05, 0.05, size=len(theta)
        )
    else:
        initial_parameters = rng.uniform(
            0, 2 * np.pi, size=len(theta)
        )

    vqe_start_time = time.perf_counter()
    result = run_vqe(
        hamiltonian,
        circuit,
        theta,
        initial_parameters,
        maxiter
    )
    vqe_runtime_seconds = time.perf_counter() - vqe_start_time
    vqe_energy = result.fun

    return {
        "dimension": dimension,
        "ansatz_type": ansatz_type,
        "n_qubits": n_qubits,
        "a": a,
        "b": b,
        "c": c,
        "depth": depth,
        "seed": seed,
        "vqe_energy": vqe_energy,
        "exact_energy": exact_energy,
        "energy_error": abs(vqe_energy - exact_energy),
        "vqe_runtime_seconds": vqe_runtime_seconds,
        "optimizer_success": bool(result.success),
        "optimizer_function_evaluations": int(result.nfev),
        "optimizer_max_evaluations": maxiter,
        "optimizer_message": str(result.message)
    }


def print_experiment_results(results):
    """Print the configuration and results for one experiment."""
    print("\n--- VQE Experiment Results ---")
    print(f"Dimension: {results['dimension']}")
    print(f"Ansatz type: {results['ansatz_type']}")
    print(f"Number of qubits: {results['n_qubits']}")
    print(
        "Hamiltonian coefficients: "
        f"a={results['a']}, b={results['b']}, c={results['c']}"
    )
    print(f"Ansatz depth: {results['depth']}")
    print(f"Random seed: {results['seed']}")

    print(f"VQE energy: {results['vqe_energy']:.8f}")
    print(f"Exact energy: {results['exact_energy']:.8f}")
    print(f"Energy error: {results['energy_error']:.8e}")
    print(f"VQE runtime (seconds): {results['vqe_runtime_seconds']:.2f}")
    print(f"Optimizer successful: {results['optimizer_success']}")
    print(
        "Objective evaluations: "
        f"{results['optimizer_function_evaluations']} / "
        f"{results['optimizer_max_evaluations']}"
    )
    print(f"Optimizer stop reason: {results['optimizer_message']}")


def run_experiment_suite(
        ansatz_type="hardware_efficient",
        seed=64, 
        maxiter=10000, 
        output_file=None
        ):
    """
    Run the suite and save each completed experiment to a CSV file.

    Returns:
        Path to the CSV file containing the run results
    """
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_path = Path("results") / f"vqe_suite_{timestamp}.csv"
    else:
        output_path = Path(output_file)
    if output_path.exists():
        raise FileExistsError(f"Results file already exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dimensions = ("1d", "2d")
    n_qubits = 9
    coefficients = [
        (1.0, 1.0, 1.0),
        (1.0, 1.0, 0.5),
        (1.0, 1.0, 1.5),
        (1.0, 0.7, 1.3)
    ]
    depths = range(1, 5)
    runs_per_configuration = 3

    seed_generator = np.random.default_rng(seed)
    total_runs = (
        len(dimensions)
        * len(coefficients)
        * len(depths)
        * runs_per_configuration
    )
    run_number = 0
    suite_start_time = time.perf_counter()

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = None

        for dimension in dimensions:
            for a, b, c in coefficients:
                for depth in depths:
                    run_seeds = seed_generator.choice(
                        1_000_000,
                        size=runs_per_configuration,
                        replace=False
                    )

                    for run_seed in run_seeds:
                        run_number += 1
                        run_seed = int(run_seed)

                        print(
                            f"Run {run_number}/{total_runs}: "
                            f"dimension={dimension}, n_qubits={n_qubits}, "
                            f"ansatz={ansatz_type}, "
                            f"a={a}, b={b}, c={c}, depth={depth}, "
                            f"seed={run_seed}"
                        )

                        result = run_single_experiment(
                            n_qubits=n_qubits,
                            a=a,
                            b=b,
                            c=c,
                            depth=depth,
                            seed=run_seed,
                            maxiter=maxiter,
                            dimension=dimension,
                            ansatz_type=ansatz_type
                        )

                        if writer is None:
                            writer = csv.DictWriter(
                                csv_file,
                                fieldnames=result.keys()
                            )
                            writer.writeheader()

                        writer.writerow(result)
                        csv_file.flush()

    suite_runtime_seconds = time.perf_counter() - suite_start_time
    print(f"Completed {run_number} experiment runs.")
    print(f"Results saved to: {output_path}")
    print(
        "Total runtime for experiment suite (seconds): "
        f"{suite_runtime_seconds:.2f}"
    )
    return output_path
