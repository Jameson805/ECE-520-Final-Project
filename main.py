import argparse

from experiments import (
    print_experiment_results,
    run_experiment_suite,
    run_single_experiment
)
from analysis import analyze_results


def main():
    parser = argparse.ArgumentParser(
        description="Heisenberg VQE Simulation"
    )
    parser.add_argument(
        "--mode",
        choices=["single", "suite", "analyze"],
        default="single",
        help="Run one experiment or the planned experiment suite, or analyze results from a CSV file"
    )
    parser.add_argument(
        "--results-file",
        help="CSV output for suite mode or CSV input for analyze mode"
    )
    parser.add_argument(
        "--ansatz-type",
        choices=["hardware_efficient", "hamiltonian_variational"],
        default="hardware_efficient",
        help="Ansatz circuit to use for single runs and experiment suites",
    )
    parser.add_argument("--n-qubits", type=int, default=2)
    parser.add_argument("--dimension", type=str, choices=["1d", "2d"], default="1d")
    parser.add_argument("--a", type=float, default=1.0)
    parser.add_argument("--b", type=float, default=1.0)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--seed", type=int, default=64)
    parser.add_argument("--maxiter", type=int, default=10000)
    args = parser.parse_args()

    if args.mode == "single":
        results = run_single_experiment(
            n_qubits=args.n_qubits,
            a=args.a,
            b=args.b,
            c=args.c,
            depth=args.depth,
            seed=args.seed,
            maxiter=args.maxiter,
            dimension=args.dimension,
            ansatz_type=args.ansatz_type
        )
        print_experiment_results(results)
    elif args.mode == "suite":
        run_experiment_suite(
            ansatz_type=args.ansatz_type,
            seed=args.seed,
            maxiter=args.maxiter,
            output_file=args.results_file
        )
    else:
        if not args.results_file:
            parser.error("--results-file is required in analyze mode")
        analyze_results(args.results_file)


if __name__ == "__main__":
    main()
