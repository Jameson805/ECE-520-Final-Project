import csv
from collections import defaultdict
from pathlib import Path


def load_results(results_file):
    """Load experiment results from a CSV file."""
    results_path = Path(results_file)

    with results_path.open("r", newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    if not rows:
        raise ValueError(f"No experiment results found in {results_path}")
    return rows


def analyze_results(results_file):
    """Print mean energy error for each experiment configuration."""
    rows = load_results(results_file)
    errors_by_configuration = defaultdict(list)

    for row in rows:
        configuration = (
            row["dimension"],
            row["n_qubits"],
            row["a"],
            row["b"],
            row["c"],
            row["depth"]
        )
        errors_by_configuration[configuration].append(
            float(row["energy_error"])
        )

    print(f"Loaded {len(rows)} runs from {results_file}")
    print("\n--- Mean Energy Error by Configuration ---")

    for configuration, errors in sorted(errors_by_configuration.items()):
        dimension, n_qubits, a, b, c, depth = configuration
        mean_error = sum(errors) / len(errors)

        print(
            f"{dimension}, n={n_qubits}, "
            f"a={a}, b={b}, c={c}, depth={depth}: "
            f"mean energy error={mean_error:.8e}"
        )
