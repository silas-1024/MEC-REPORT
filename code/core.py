"""
Core mathematical models for the MEC Stackelberg offloading game.

Provides:
- `generate_params`: reproducible user-parameter generation
- `follower_equilibrium`: relaxed distributed best-response solver
- `leader_price_search`: grid-based backward induction for the Stackelberg leader
- `centralized_optimum`: projected gradient ascent for the social-welfare upper bound
- `MECStackelbergSimulator`: convenience class that bundles parameters with solver calls
"""

import numpy as np


# ── Parameter generation ──────────────────────────────────────────────

def generate_params(n_users: int, seed: int):
    """Generate reproducible normalized (b, q, s) user parameters."""
    rng = np.random.default_rng(seed)
    b = rng.uniform(1.1, 2.2, n_users)
    q = rng.uniform(0.9, 1.5, n_users)
    s = rng.uniform(0.8, 1.2, n_users)
    return b, q, s


# ── Scalar helpers ────────────────────────────────────────────────────

def edge_load(x, s):
    """Aggregate edge CPU load L(x) = s @ x."""
    return float(np.dot(s, x))


def social_welfare(x, b, q, s, theta, kappa):
    """W(x) from the report — network-level welfare excluding price transfers.

    Note on congestion: the pairwise term -θ Σ_{i<j} s_i s_j x_i x_j
    is counted **once**; summing user utilities u_i would count it twice.
    """
    x = np.asarray(x)
    L = edge_load(x, s)
    benefit = float(np.dot(b, x))
    private_cost = 0.5 * float(np.dot(q, x * x))
    sx = s * x
    pair_sum = 0.5 * ((float(np.sum(sx)) ** 2) - float(np.dot(sx, sx)))
    congestion = theta * pair_sum
    server_cost = 0.5 * kappa * L * L
    return benefit - private_cost - congestion - server_cost


def server_utility(p, x, s, kappa):
    """V(p; x) = p·L − (κ/2)·L²."""
    L = edge_load(x, s)
    return p * L - 0.5 * kappa * L * L


# ── Follower subgame ──────────────────────────────────────────────────

def follower_equilibrium(p, b, q, s, theta, *,
                         rho=0.65, tol=1e-8, max_iter=5000,
                         x0=None, return_history=False):
    """Relaxed distributed best response for the non-cooperative follower game.

    Parameters
    ----------
    p : float
        Announced unit computing price.
    b, q, s : ndarray
        User parameters (benefit, curvature, CPU demand).
    theta : float
        Congestion-coupling coefficient.
    rho : float
        Relaxation factor (0, 1].
    tol : float
        Stopping threshold on ‖x_new − x‖₂.
    max_iter : int
        Maximum iteration count.
    x0 : ndarray or None
        Initial strategy vector; zeros if None.
    return_history : bool
        If True, also return the residual history array.

    Returns
    -------
    x : ndarray
        Equilibrium strategy vector.
    it : int
        Number of iterations used.
    history : ndarray (optional)
        Residual ‖x_new − x‖₂ per iteration.
    """
    n = len(b)
    if x0 is None:
        x = np.zeros(n, dtype=float)
    else:
        x = np.clip(np.asarray(x0, dtype=float), 0.0, 1.0)

    history = []
    for it in range(1, max_iter + 1):
        L = edge_load(x, s)
        x_br = np.clip((b - p * s - theta * s * (L - s * x)) / q, 0.0, 1.0)
        x_new = (1.0 - rho) * x + rho * x_br
        residual = float(np.linalg.norm(x_new - x, ord=2))
        history.append(residual)
        x = x_new
        if residual < tol:
            break

    if return_history:
        return x, it, np.asarray(history)
    return x, it


# ── Leader problem ────────────────────────────────────────────────────

def leader_price_search(b, q, s, theta, kappa, *,
                        p_max=2.5, n_grid=151, rho=0.65, tol=1e-8):
    """Grid-based backward induction for the Stackelberg leader price.

    Returns a dict with keys:
        p_star, x_star, server_utility, social_welfare, load,
        iterations_at_p_star, prices, leader_utilities, leader_loads,
        leader_welfare, leader_iterations
    """
    prices = np.linspace(0.0, p_max, n_grid)
    utilities = np.empty_like(prices)
    loads = np.empty_like(prices)
    welfare = np.empty_like(prices)
    iterations = np.empty_like(prices, dtype=int)

    best_idx = 0
    best_x = None
    best_v = -np.inf

    for idx, p in enumerate(prices):
        x, it = follower_equilibrium(p, b, q, s, theta, rho=rho, tol=tol)
        v = server_utility(p, x, s, kappa)
        utilities[idx] = v
        loads[idx] = edge_load(x, s)
        welfare[idx] = social_welfare(x, b, q, s, theta, kappa)
        iterations[idx] = it
        if v > best_v:
            best_v = v
            best_idx = idx
            best_x = x.copy()

    return {
        "p_star":              float(prices[best_idx]),
        "x_star":              best_x,
        "server_utility":      float(utilities[best_idx]),
        "social_welfare":      float(welfare[best_idx]),
        "load":                float(loads[best_idx]),
        "iterations_at_p_star": int(iterations[best_idx]),
        "prices":              prices,
        "leader_utilities":    utilities,
        "leader_loads":        loads,
        "leader_welfare":      welfare,
        "leader_iterations":   iterations,
    }


# ── Centralized benchmark ─────────────────────────────────────────────

def centralized_optimum(b, q, s, theta, kappa, *,
                        tol=1e-10, max_iter=20000):
    """Projected gradient ascent for the centralized social-welfare maximizer.

    Returns (x_opt, iterations_used).
    """
    n = len(b)
    x = np.zeros(n, dtype=float)

    outer_ss = np.outer(s, s)
    Q = (np.diag(q)
         + theta * (outer_ss - np.diag(s * s))
         + kappa * outer_ss)

    eig_max = float(np.max(np.linalg.eigvalsh(Q)))
    eta = 0.9 / max(eig_max, 1e-12)

    for it in range(1, max_iter + 1):
        grad = b - Q @ x
        x_new = np.clip(x + eta * grad, 0.0, 1.0)
        residual = float(np.linalg.norm(x_new - x, ord=2))
        x = x_new
        if residual < tol:
            break

    return x, it


# ── Unpriced baseline ─────────────────────────────────────────────────

def unpriced_game(b, q, s, theta, kappa, *, rho=0.65, tol=1e-8):
    """Solve the follower game at price 0. Returns a dict with keys:
    x, iterations, social_welfare, server_utility, load."""
    x, it = follower_equilibrium(0.0, b, q, s, theta, rho=rho, tol=tol)
    return {
        "x":              x,
        "iterations":     it,
        "social_welfare": social_welfare(x, b, q, s, theta, kappa),
        "server_utility": server_utility(0.0, x, s, kappa),
        "load":           edge_load(x, s),
    }


# ── Convenience wrapper ───────────────────────────────────────────────

class MECStackelbergSimulator:
    """Convenience class that holds user parameters internally.

    Mirrors the original ``simulation.py`` API for backward compatibility.
    Use this when you want a quick single-scenario run without threading
    parameter arrays through every function call.
    """

    def __init__(self, n_users=20, theta=0.035, kappa=0.06, seed=7):
        self.n = int(n_users)
        self.theta = float(theta)
        self.kappa = float(kappa)
        self.b, self.q, self.s = generate_params(self.n, seed)

    def social_welfare(self, x):
        return social_welfare(x, self.b, self.q, self.s, self.theta, self.kappa)

    def server_revenue(self, price):
        x, _ = follower_equilibrium(price, self.b, self.q, self.s, self.theta,
                                     rho=0.65, tol=1e-8)
        load = edge_load(x, self.s)
        revenue = server_utility(price, x, self.s, self.kappa)
        return revenue, load, x

    def follower_best_response_ne(self, price, *, rho=0.65, max_iter=1000,
                                  tol=1e-8, initial=None, return_history=False):
        if initial is None:
            x0 = np.full(self.n, 0.2, dtype=float)
        else:
            x0 = np.asarray(initial, dtype=float).copy()

        if return_history:
            x, it, hist = follower_equilibrium(price, self.b, self.q, self.s,
                                                self.theta, rho=rho, tol=tol,
                                                max_iter=max_iter, x0=x0,
                                                return_history=True)
            return x, hist
        else:
            x, it = follower_equilibrium(price, self.b, self.q, self.s,
                                          self.theta, rho=rho, tol=tol,
                                          max_iter=max_iter, x0=x0)
            return x

    def solve_stackelberg_by_grid(self, p_max=2.5, n_grid=151):
        result = leader_price_search(self.b, self.q, self.s, self.theta,
                                      self.kappa, p_max=p_max, n_grid=n_grid)
        return (result["p_star"], result["server_utility"], result["load"],
                result["x_star"], result["prices"], result["leader_utilities"])

    def centralized_social_optimum(self, max_iter=20000, tol=1e-9):
        x, _ = centralized_optimum(self.b, self.q, self.s, self.theta,
                                    self.kappa, tol=tol, max_iter=max_iter)
        return x
