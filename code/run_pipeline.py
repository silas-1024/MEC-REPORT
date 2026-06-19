#!/usr/bin/env python3
"""
Reproduce all results for the DSBR-based MEC offloading paper.

Usage:
    python run_pipeline.py

Output layout:
    results/
    ├── figures/          *.pdf / *.png
    ├── csv/              *.csv
    ├── numerical_summary.txt
    └── summary_extra.txt
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from dsbr_mechanism import run_main_simulation
from sensitivity_analysis import run_supplementary_analysis


def main():
    results_dir = _HERE.parent / "results"

    print("=" * 60)
    print("DSBR MEC Offloading -- Full Reproduction Pipeline")
    print("=" * 60)

    print("\n[1/2] Running main DSBR simulation ...")
    run_main_simulation(results_dir)

    print("\n[2/2] Running supplementary analysis (kappa, scalability, MC) ...")
    run_supplementary_analysis(results_dir)

    print("\n" + "=" * 60)
    print("All done. Output in:", results_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()
