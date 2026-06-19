"""
DSBR mechanism simulation: default-scenario analysis.

Reproduces the main numerical results for the proposed Distributed Stackelberg
Best Response (DSBR) offloading mechanism, including convergence behavior,
leader price response, performance comparison with baselines, and sensitivity
to congestion coupling.

Produces:
    - results/figures/fig1_convergence.{pdf,png}
    - results/figures/fig2_price_revenue.{pdf,png}
    - results/figures/fig3_performance_comparison.{pdf,png}
    - results/figures/fig4_theta_trend.{pdf,png}
    - results/csv/main_comparison.csv
    - results/numerical_summary.txt
"""

import numpy as np
from pathlib import Path

from core import (
    MECStackelbergSimulator,
    social_welfare,
)
from plot_utils import plot_line
from io_utils import ensure_dirs, write_csv, write_text


def run_main_simulation(results_dir: str | Path):
    out_dir, fig_dir, csv_dir = ensure_dirs(results_dir)

    sim = MECStackelbergSimulator(n_users=20, theta=0.035, kappa=0.06, seed=7)
    p_star, rev_star, load_star, x_star, p_grid, revenues = sim.solve_stackelberg_by_grid()
    x_star, residual = sim.follower_best_response_ne(p_star, return_history=True)

    # ── Baselines ────────────────────────────────────────────────────
    x_unpriced = sim.follower_best_response_ne(0.0)
    x_full = np.ones(sim.n)
    x_local = np.zeros(sim.n)
    x_central = sim.centralized_social_optimum()

    scheme_data = {
        "Centralized optimum": (sim.social_welfare(x_central), 0.0,
                                float(np.dot(sim.s, x_central))),
        "Proposed Stackelberg": (sim.social_welfare(x_star), rev_star, load_star),
        "Unpriced game":        (sim.social_welfare(x_unpriced),
                                 sim.server_revenue(0.0)[0],
                                 float(np.dot(sim.s, x_unpriced))),
        "Full offloading":      (sim.social_welfare(x_full), 0.0,
                                 float(np.dot(sim.s, x_full))),
        "Local only":           (sim.social_welfare(x_local), 0.0, 0.0),
    }

    # ── Figure 1: convergence ────────────────────────────────────────
    import matplotlib.pyplot as plt

    plt.figure(figsize=(5.2, 3.5))
    plt.semilogy(np.arange(1, len(residual) + 1), residual, marker="o", markersize=3)
    plt.xlabel("Follower iteration")
    plt.ylabel("Best-response residual")
    plt.title("Convergence at the Stackelberg Price")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_convergence.pdf")
    plt.savefig(fig_dir / "fig1_convergence.png", dpi=220)
    plt.close()

    # ── Figure 2: leader price response ──────────────────────────────
    plt.figure(figsize=(5.4, 3.5))
    plt.plot(p_grid, revenues, linewidth=1.8)
    plt.axvline(p_star, linestyle="--", linewidth=1.2, label=f"p*={p_star:.3f}")
    plt.xlabel("Unit computing price")
    plt.ylabel("Server utility")
    plt.title("Leader Utility Under Follower Equilibrium")
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_price_revenue.pdf")
    plt.savefig(fig_dir / "fig2_price_revenue.png", dpi=220)
    plt.close()

    # ── Figure 3: performance comparison ─────────────────────────────
    labels = list(scheme_data.keys())
    welfare = [scheme_data[k][0] for k in labels]
    server_u = [scheme_data[k][1] for k in labels]
    loads = [scheme_data[k][2] for k in labels]
    x = np.arange(len(labels))
    width = 0.28

    plt.figure(figsize=(7.2, 3.9))
    plt.bar(x - width, welfare, width, label="Social welfare")
    plt.bar(x, server_u, width, label="Server utility")
    plt.bar(x + width, loads, width, label="Edge load")
    plt.xticks(x, labels, rotation=17, ha="right")
    plt.ylabel("Normalized value")
    plt.title("Performance Comparison")
    plt.legend(frameon=False)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_performance_comparison.pdf")
    plt.savefig(fig_dir / "fig3_performance_comparison.png", dpi=220)
    plt.close()

    # ── Figure 4: theta trend ────────────────────────────────────────
    theta_grid = np.linspace(0.0, 0.10, 6)
    sw_cent, sw_stack, sw_un = [], [], []
    for theta in theta_grid:
        s2 = MECStackelbergSimulator(n_users=20, theta=float(theta),
                                     kappa=0.06, seed=7)
        p2, _, l2, xs2, _, _ = s2.solve_stackelberg_by_grid()
        xu2 = s2.follower_best_response_ne(0.0)
        xc2 = s2.centralized_social_optimum()
        sw_stack.append(s2.social_welfare(xs2))
        sw_un.append(s2.social_welfare(xu2))
        sw_cent.append(s2.social_welfare(xc2))

    plt.figure(figsize=(6.3, 3.8))
    plt.plot(theta_grid, sw_cent, marker="s", label="Centralized optimum")
    plt.plot(theta_grid, sw_stack, marker="o", label="Proposed Stackelberg")
    plt.plot(theta_grid, sw_un, marker="^", label="Unpriced game")
    plt.xlabel("Congestion coupling coefficient $\\theta$")
    plt.ylabel("Social welfare")
    plt.title("Trend Under Stronger Congestion Coupling")
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_theta_trend.pdf")
    plt.savefig(fig_dir / "fig4_theta_trend.png", dpi=220)
    plt.close()

    # ── CSV: main comparison ─────────────────────────────────────────
    csv_rows = []
    for scheme_name, (w, v, l) in scheme_data.items():
        csv_rows.append({
            "Scheme": scheme_name,
            "Social_Welfare": round(w, 4),
            "Server_Utility": round(v, 4),
            "Edge_Load": round(l, 4),
        })
    write_csv(csv_dir / "main_comparison.csv", csv_rows,
              ["Scheme", "Social_Welfare", "Server_Utility", "Edge_Load"])

    # ── Summary text ─────────────────────────────────────────────────
    lines = [
        "Main Simulation — Numerical Summary",
        "====================================",
        f"N = {sim.n}    theta = {sim.theta}    kappa = {sim.kappa}",
        f"Optimal Stackelberg price p* = {p_star:.4f}",
        f"Server utility at p*          = {rev_star:.4f}",
        f"Aggregate edge load at p*     = {load_star:.4f}",
        "",
        f"{'Scheme':24s} {'Welfare':>9s} {'Srv_Util':>9s} {'Load':>9s}",
        "-" * 54,
    ]
    for name, (w, v, l) in scheme_data.items():
        lines.append(f"{name:24s} {w:9.4f} {v:9.4f} {l:9.4f}")
    lines.append("")
    gain = 100 * (scheme_data['Proposed Stackelberg'][0]
                  - scheme_data['Unpriced game'][0]) / abs(scheme_data['Unpriced game'][0])
    reduction = 100 * (scheme_data['Unpriced game'][2]
                       - scheme_data['Proposed Stackelberg'][2]) / scheme_data['Unpriced game'][2]
    ratio = 100 * scheme_data['Proposed Stackelberg'][0] / scheme_data['Centralized optimum'][0]
    lines.append(f"Welfare gain (Proposed vs Unpriced): {gain:.1f}%")
    lines.append(f"Load reduction (Proposed vs Unpriced): {reduction:.1f}%")
    lines.append(f"Welfare ratio (Proposed / Centralized): {ratio:.1f}%")

    summary = "\n".join(lines)
    write_text(out_dir / "numerical_summary.txt", summary)
    print(summary)


if __name__ == "__main__":
    HERE = Path(__file__).resolve().parent
    run_main_simulation(HERE.parent / "results")
