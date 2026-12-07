# Heisenberg VQE Project

This project compares hardware-efficient and Hamiltonian-variational VQE ansatzes on 9-qubit open 1D and 2D Heisenberg lattices using ideal statevector simulation.

## Files

- `main.py` — command-line entry point for single runs, full suites, and analysis.
- `experiments.py` — defines experiment configurations and writes per-run results to CSV.
- `ansatz.py` — builds the hardware-efficient and Hamiltonian-variational circuits.
- `hamiltonian.py` — constructs the 1D-chain and 2D-lattice Hamiltonians.
- `vqe.py` — evaluates statevector energies and runs COBYLA optimization.
- `exact.py` — computes reference ground-state energies by exact diagonalization.
- `analysis.py` — creates error plots and summary tables from result CSVs.
- `results/` — contains the result CSVs, plots, and summary tables used in the report.
- `Project_Description.txt` — contains the project brief and grading rubric for reference

## Recreate the report results

Run these four commands from the project directory. They use the suite defaults (seed 64 and a 10,000-evaluation limit) and write to new CSV filenames so existing results are preserved.

```powershell
python main.py --mode suite --ansatz-type hardware_efficient --results-file results/recreated_hardware_efficient.csv
python main.py --mode analyze --results-file results/recreated_hardware_efficient.csv
python main.py --mode suite --ansatz-type hamiltonian_variational --results-file results/recreated_hamiltonian_variational.csv
python main.py --mode analyze --results-file results/recreated_hamiltonian_variational.csv
```

Note these simulations take a decent time to run (about 2 hours on my machine); see main.py and 
experiments.py for additional configuration options to simplify runs if necessary
