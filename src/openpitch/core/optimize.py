# SPDX-License-Identifier: GPL-3.0-or-later
"""Small numerical helpers shared by the fits in core (no scipy in the base install)."""

from __future__ import annotations

import numpy as np


def levenberg_marquardt(f, x0: np.ndarray, iterations: int = 100) -> tuple[np.ndarray, float]:
    """Minimize ``|f(x)|^2`` from ``x0`` (numerical Jacobian); the solution and its cost."""
    x = x0.astype(np.float64).copy()
    r = f(x)
    cost = float(r @ r)
    lam = 1e-3
    for _ in range(iterations):
        jac = np.empty((len(r), len(x)))
        for j in range(len(x)):
            step = 1e-6 * max(1.0, abs(x[j]))
            e = np.zeros_like(x)
            e[j] = step
            jac[:, j] = (f(x + e) - f(x - e)) / (2 * step)
        g = jac.T @ r
        a = jac.T @ jac
        improved = done = False
        delta = np.zeros_like(x)
        while lam < 1e10:
            try:
                delta = np.linalg.solve(a + lam * np.diag(np.diag(a) + 1e-12), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            trial = f(x + delta)
            trial_cost = float(trial @ trial)
            if trial_cost < cost:
                x, r = x + delta, trial
                done = cost - trial_cost < 1e-14 * max(cost, 1e-30)
                cost = trial_cost
                lam = max(lam / 10, 1e-12)
                improved = True
                break
            lam *= 10
        if not improved or done or float(np.max(np.abs(delta))) < 1e-12:
            break
    return x, cost
