# MEC Stackelberg Offloading — Simulation Package

Code for the course report: *Stackelberg Game-Based Distributed Computation
Offloading and Pricing in MEC-Enabled Next-Generation Wireless Networks*.

## Directory Structure

```
mec_report/
├── code/                          # Source code (Python)
│   ├── core.py                    #   Core mathematical models
│   ├── plot_utils.py              #   Shared plotting helpers
│   ├── io_utils.py                #   CSV / text output helpers
│   ├── experiments_main.py        #   Main experiment (default scenario)
│   ├── experiments_extra.py       #   Extra experiments (κ, scalability, MC)
│   └── run_all.py                 # ★ Single entry point
├── results/                       # Generated output (created by run_all.py)
│   ├── figures/                   #   PDF and PNG figures
│   ├── csv/                       #   Numerical results as CSV
│   ├── numerical_summary.txt      #   Main experiment summary
│   └── summary_extra.txt          #   Extra experiments summary
├── pics/                          # pics for paper
└── README.md
```

## Quick Start

```bash
cd mec_report_pkg/code
python run_all.py
```

Outputs will appear in `mec_report_pkg/results/`.

## Module Overview


| Module                 | Responsibility                                                                                                         |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `core.py`              | Parameter generation, follower equilibrium, leader price search, centralized optimum,`MECStackelbergSimulator` wrapper |
| `plot_utils.py`        | `plot_line()` and `plot_boxplot()` with consistent styling                                                             |
| `io_utils.py`          | `ensure_dirs()` / `write_csv()` / `write_text()`                                                                       |
| `experiments_main.py`  | Default N=20 scenario: convergence, price response, performance comparison, θ sensitivity                             |
| `experiments_extra.py` | κ sensitivity (9 values), scalability (N=5…120, 10 trials each), Monte Carlo (30 seeds)                              |
| `run_all.py`           | Orchestrates all of the above —**the one thing you run**                                                              |

## Dependencies

- Python ≥ 3.10
- NumPy
- Matplotlib
