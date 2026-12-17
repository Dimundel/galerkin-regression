"""Lasso for small, full-rank libraries with an explicit optimality check."""
import numpy as np


def lasso(x, y, penalty):
    """Minimize ||y-Xw||²/(2n) + penalty*||w||₁ without a free intercept.

    At most eight columns enter any of the libraries in this study. On an
    active set with known signs the optimality equations are linear. A step
    stops at the first zero crossing so that no sign is silently reversed.
    """
    if penalty <= 0 or y.shape != (len(x),):
        raise ValueError("Expected a positive penalty and a vector response")
    gram, rhs = x.T @ x / len(x), x.T @ y / len(x)
    w = np.zeros_like(rhs)
    signs = np.zeros_like(w)
    tol = 1e-10 * max(1., np.linalg.norm(rhs, ord=np.inf))
    for _ in range(1000):
        correlation = rhs - gram @ w
        violation = np.abs(correlation) - penalty
        violation[signs != 0] = 0.
        j = np.argmax(violation)
        if violation[j] <= tol:
            # Check both halves of the KKT conditions at the returned point.
            dual = correlation - penalty * np.sign(w)
            if np.all(np.abs(dual) <= tol + penalty * (w == 0)):
                return w
            raise ArithmeticError("Lasso active-set residual above tolerance")

        signs[j] = np.sign(correlation[j])
        while np.any(signs):
            active = np.flatnonzero(signs)
            target = np.linalg.solve(gram[np.ix_(active, active)],
                                     rhs[active] - penalty * signs[active])
            wrong = target * signs[active] <= 0.
            if not np.any(wrong):
                w[active] = target
                break
            # The disputed coefficients hit zero at different step lengths.
            delta = target - w[active]
            steps = -w[active[wrong]] / delta[wrong]
            hit = np.argmin(steps)
            w[active] += steps[hit] * delta
            drop = active[wrong][hit]
            w[drop] = signs[drop] = 0.
    raise ArithmeticError("Lasso failed to converge")
