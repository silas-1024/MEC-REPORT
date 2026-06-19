"""
Supplementary analysis: server-penalty sensitivity, network scalability,
and Monte Carlo robustness for the DSBR mechanism.

Produces:
    - results/figures/fig_kappa_*.png
    - results/figures/fig_scalability_*.png
    - results/figures/fig_monte_carlo_boxplot.png
    - results/csv/kappa_sensitivity.csv
    - results/csv/scalability.csv
    - results/csv/monte_carlo_robustness.csv
    - results/summary_extra.txt
"""

import time
import numpy as np
from pathlib import Path

from core import (
    generate_params,
    edge_load,
    social_welfare,
    server_utility,
    follower_equilibrium,
    leader_price_search,
    centralized_optimum,
    unpriced_game,
)
from plot_utils import plot_line, plot_boxplot
from io_utils import ensure_dirs, write_csv, write_text


def run_kappa_sensitivity(fig_dir, csv_dir, *,
                          default_n=20, theta=0.035, seed=2026,
                          p_max=2.5, n_grid=151, rho=0.65, tol=1e-8,
                          kappa_min=0.0, kappa_max=0.15, kappa_points=9):
    """Vary the server load-penalty coefficient kappa and track price/load/welfare."""
    b, q, s = generate_params(default_n, seed)
    rows = []

    for kappa in np.linspace(kappa_min, kappa_max, kappa_points):
        stack = leader_price_search(b, q, s, theta, kappa,
                                    p_max=p_max, n_grid=n_grid, rho=rho, tol=tol)
        unp = unpriced_game(b, q, s, theta, kappa, rho=rho, tol=tol)
        x_cent, cent_it = centralized_optimum(b, q, s, theta, kappa)
        w_cent = social_welfare(x_cent, b, q, s, theta, kappa)

        rows.append({
            "kappa": float(kappa),
            "p_star": stack["p_star"],
            "W_stackelberg": stack["social_welfare"],
            "W_centralized": float(w_cent),
            "W_unpriced": unp["social_welfare"],
            "V_stackelberg": stack["server_utility"],
            "V_unpriced": unp["server_utility"],
            "L_stackelberg": stack["load"],
            "L_centralized": edge_load(x_cent, s),
            "L_unpriced": unp["load"],
            "iters_stackelberg": stack["iterations_at_p_star"],
            "iters_centralized": int(cent_it),
        })

    write_csv(csv_dir / "kappa_sensitivity.csv", rows, [*rows[0].keys()])

    x_axis = [r["kappa"] for r in rows]
    plot_line(x_axis, [[r["p_star"] for r in rows]], ["Stackelberg price"],
              "Server load-penalty coefficient kappa", "Optimal unit price p*",
              "Price Response to Server Load Penalty",
              fig_dir / "fig_kappa_price.png")
    plot_line(x_axis,
              [[r["L_stackelberg"] for r in rows],
               [r["L_centralized"] for r in rows],
               [r["L_unpriced"] for r in rows]],
              ["Proposed Stackelberg", "Centralized optimum", "Unpriced game"],
              "Server load-penalty coefficient kappa", "Aggregate edge load",
              "Edge Load Under Different Server Load Penalties",
              fig_dir / "fig_kappa_load.png")
    plot_line(x_axis,
              [[r["W_stackelberg"] for r in rows],
               [r["W_centralized"] for r in rows],
               [r["W_unpriced"] for r in rows]],
              ["Proposed Stackelberg", "Centralized optimum", "Unpriced game"],
              "Server load-penalty coefficient kappa", "Social welfare",
              "Welfare Under Different Server Load Penalties",
              fig_dir / "fig_kappa_welfare.png")

    return rows


def run_scalability_study(fig_dir, csv_dir, *,
                          theta=0.035, kappa=0.06, seed=2026,
                          p_max=2.5, n_grid=151, rho=0.65, tol=1e-8,
                          n_values="5,10,20,40,80,120", trials=10):
    """Evaluate welfare ratio, iteration count, and runtime across network sizes."""
    rows = []
    n_list = [int(v) for v in n_values.split(",") if v.strip()]

    for n_users in n_list:
        ratios, iterations, runtimes, loads, prices = [], [], [], [], []

        for t in range(trials):
            s = seed + 1000 * n_users + t
            b, q, s_arr = generate_params(n_users, s)

            start = time.perf_counter()
            stack = leader_price_search(b, q, s_arr, theta, kappa,
                                        p_max=p_max, n_grid=n_grid, rho=rho, tol=tol)
            runtime = time.perf_counter() - start

            x_cent, _ = centralized_optimum(b, q, s_arr, theta, kappa)
            w_cent = social_welfare(x_cent, b, q, s_arr, theta, kappa)
            ratio = stack["social_welfare"] / w_cent if abs(w_cent) > 1e-12 else np.nan

            ratios.append(ratio)
            iterations.append(stack["iterations_at_p_star"])
            runtimes.append(runtime)
            loads.append(stack["load"])
            prices.append(stack["p_star"])

        rows.append({
            "N": n_users,
            "welfare_ratio_mean": float(np.mean(ratios)),
            "welfare_ratio_std": float(np.std(ratios, ddof=1)) if len(ratios) > 1 else 0.0,
            "iterations_mean": float(np.mean(iterations)),
            "iterations_std": float(np.std(iterations, ddof=1)) if len(iterations) > 1 else 0.0,
            "runtime_seconds_mean": float(np.mean(runtimes)),
            "runtime_seconds_std": float(np.std(runtimes, ddof=1)) if len(runtimes) > 1 else 0.0,
            "load_mean": float(np.mean(loads)),
            "load_std": float(np.std(loads, ddof=1)) if len(loads) > 1 else 0.0,
            "p_star_mean": float(np.mean(prices)),
            "p_star_std": float(np.std(prices, ddof=1)) if len(prices) > 1 else 0.0,
        })

    write_csv(csv_dir / "scalability.csv", rows, [*rows[0].keys()])

    x_axis = [r["N"] for r in rows]
    plot_line(x_axis, [[100.0 * r["welfare_ratio_mean"] for r in rows]],
              ["W_stack / W_cent"], "Number of devices N",
              "Welfare ratio (%)", "Scalability of Welfare Efficiency",
              fig_dir / "fig_scalability_welfare_ratio.png")
    plot_line(x_axis, [[r["iterations_mean"] for r in rows]],
              ["Follower iterations"], "Number of devices N",
              "Mean iterations at p*", "Follower Convergence vs. Network Size",
              fig_dir / "fig_scalability_iterations.png")
    plot_line(x_axis, [[r["runtime_seconds_mean"] for r in rows]],
              ["Runtime"], "Number of devices N",
              "Mean leader-search runtime (s)", "Runtime vs. Network Size",
              fig_dir / "fig_scalability_runtime.png")

    return rows


def run_monte_carlo_study(fig_dir, csv_dir, *,
                          default_n=20, theta=0.035, kappa=0.06, seed=2026,
                          p_max=2.5, n_grid=151, rho=0.65, tol=1e-8,
                          mc_trials=30):
    """Evaluate robustness to random user parameter draws."""
    rows = []

    for t in range(mc_trials):
        s = seed + t
        b, q, s_arr = generate_params(default_n, s)

        stack = leader_price_search(b, q, s_arr, theta, kappa,
                                    p_max=p_max, n_grid=n_grid, rho=rho, tol=tol)
        unp = unpriced_game(b, q, s_arr, theta, kappa, rho=rho, tol=tol)
        x_cent, _ = centralized_optimum(b, q, s_arr, theta, kappa)
        w_cent = social_welfare(x_cent, b, q, s_arr, theta, kappa)
        l_cent = edge_load(x_cent, s_arr)

        welfare_improvement = (stack["social_welfare"] - unp["social_welfare"]) / abs(unp["social_welfare"])
        load_reduction = (unp["load"] - stack["load"]) / unp["load"]
        welfare_ratio = stack["social_welfare"] / w_cent

        rows.append({
            "seed": s,
            "p_star": stack["p_star"],
            "W_stackelberg": stack["social_welfare"],
            "W_centralized": float(w_cent),
            "W_unpriced": unp["social_welfare"],
            "V_stackelberg": stack["server_utility"],
            "L_stackelberg": stack["load"],
            "L_centralized": l_cent,
            "L_unpriced": unp["load"],
            "welfare_improvement_over_unpriced": float(welfare_improvement),
            "load_reduction_over_unpriced": float(load_reduction),
            "welfare_ratio_to_centralized": float(welfare_ratio),
            "iterations_at_p_star": stack["iterations_at_p_star"],
        })

    write_csv(csv_dir / "monte_carlo_robustness.csv", rows, [*rows[0].keys()])

    data_percent = [
        [100.0 * r["welfare_improvement_over_unpriced"] for r in rows],
        [100.0 * r["load_reduction_over_unpriced"] for r in rows],
        [100.0 * r["welfare_ratio_to_centralized"] for r in rows],
    ]
    labels = ["W gain vs\nunpriced", "Load reduction\nvs unpriced",
              "W ratio to\ncentralized"]
    plot_boxplot(data_percent, labels, "Percentage (%)",
                 f"Monte Carlo Robustness over {mc_trials} Random Seeds",
                 fig_dir / "fig_monte_carlo_boxplot.png")

    return rows


def generate_summary(rows_kappa, rows_scalability, rows_mc, out_dir):
    """Write a plain-text summary of all supplementary analyses."""
    def mean_std(rows, key, scale=1.0):
        vals = np.asarray([r[key] for r in rows], dtype=float) * scale
        return (float(np.mean(vals)),
                float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

    mc_w_g_m, mc_w_g_s = mean_std(rows_mc, "welfare_improvement_over_unpriced", 100.0)
    mc_l_r_m, mc_l_r_s = mean_std(rows_mc, "load_reduction_over_unpriced", 100.0)
    mc_r_m, mc_r_s = mean_std(rows_mc, "welfare_ratio_to_centralized", 100.0)
    mc_p_m, mc_p_s = mean_std(rows_mc, "p_star", 1.0)

    lines = [
        "Supplementary Analysis Results",
        "==============================",
        "",
        "Monte Carlo robustness (30 random seeds):",
        f"- Mean welfare improvement over unpriced game: {mc_w_g_m:.2f}% +/- {mc_w_g_s:.2f}%.",
        f"- Mean load reduction over unpriced game: {mc_l_r_m:.2f}% +/- {mc_l_r_s:.2f}%.",
        f"- Mean welfare ratio to centralized optimum: {mc_r_m:.2f}% +/- {mc_r_s:.2f}%.",
        f"- Mean Stackelberg price: {mc_p_m:.4f} +/- {mc_p_s:.4f}.",
        "",
        "Kappa sensitivity endpoints:",
        f"- At kappa={rows_kappa[0]['kappa']:.4f}: p*={rows_kappa[0]['p_star']:.4f}, "
        f"L_stack={rows_kappa[0]['L_stackelberg']:.4f}, W_stack={rows_kappa[0]['W_stackelberg']:.4f}.",
        f"- At kappa={rows_kappa[-1]['kappa']:.4f}: p*={rows_kappa[-1]['p_star']:.4f}, "
        f"L_stack={rows_kappa[-1]['L_stackelberg']:.4f}, W_stack={rows_kappa[-1]['W_stackelberg']:.4f}.",
        "",
        "Scalability endpoints:",
        f"- At N={rows_scalability[0]['N']}: welfare ratio={100*rows_scalability[0]['welfare_ratio_mean']:.2f}%, "
        f"iterations={rows_scalability[0]['iterations_mean']:.2f}, "
        f"runtime={rows_scalability[0]['runtime_seconds_mean']:.4f}s.",
        f"- At N={rows_scalability[-1]['N']}: welfare ratio={100*rows_scalability[-1]['welfare_ratio_mean']:.2f}%, "
        f"iterations={rows_scalability[-1]['iterations_mean']:.2f}, "
        f"runtime={rows_scalability[-1]['runtime_seconds_mean']:.4f}s.",
        "",
        "Generated figures:",
    ]
    for name in ["fig_kappa_price.png", "fig_kappa_load.png", "fig_kappa_welfare.png",
                 "fig_scalability_welfare_ratio.png", "fig_scalability_iterations.png",
                 "fig_scalability_runtime.png", "fig_monte_carlo_boxplot.png"]:
        lines.append(f"- {name}")

    summary = "\n".join(lines)
    write_text(out_dir / "summary_extra.txt", summary)
    print(summary)


def run_supplementary_analysis(results_dir: str | Path, **kw):
    """Run kappa sensitivity, scalability, and Monte Carlo analyses together.

    Keyword arguments override the default parameter values shown below.
    """
    defaults = dict(
        default_n=20, theta=0.035, kappa=0.06, seed=2026,
        p_max=2.5, n_grid=151, rho=0.65, tol=1e-8,
        kappa_min=0.0, kappa_max=0.15, kappa_points=9,
        n_values="5,10,20,40,80,120", trials=10,
        mc_trials=30,
    )
    defaults.update(kw)
    p = defaults

    out_dir, fig_dir, csv_dir = ensure_dirs(results_dir)

    rk = run_kappa_sensitivity(
        fig_dir, csv_dir,
        default_n=p["default_n"], theta=p["theta"], seed=p["seed"],
        p_max=p["p_max"], n_grid=p["n_grid"], rho=p["rho"], tol=p["tol"],
        kappa_min=p["kappa_min"], kappa_max=p["kappa_max"],
        kappa_points=p["kappa_points"])

    rs = run_scalability_study(
        fig_dir, csv_dir,
        theta=p["theta"], kappa=p["kappa"], seed=p["seed"],
        p_max=p["p_max"], n_grid=p["n_grid"], rho=p["rho"], tol=p["tol"],
        n_values=p["n_values"], trials=p["trials"])

    rm = run_monte_carlo_study(
        fig_dir, csv_dir,
        default_n=p["default_n"], theta=p["theta"], kappa=p["kappa"], seed=p["seed"],
        p_max=p["p_max"], n_grid=p["n_grid"], rho=p["rho"], tol=p["tol"],
        mc_trials=p["mc_trials"])

    generate_summary(rk, rs, rm, out_dir)


if __name__ == "__main__":
    HERE = Path(__file__).resolve().parent
    run_supplementary_analysis(HERE.parent / "results")
