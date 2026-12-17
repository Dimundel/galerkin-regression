"""Temporal test functions for ODEs and for the nodal equations of a rod.

The uniform polynomial tests and the temporal covariance approximation follow
Messenger & Bortz (2021), doi:10.1137/20M1343166. We prescribe the window
and the spacing of its centres. The spatial discretization is independent.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_triangular
from scipy.signal import savgol_coeffs
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class Tests:
    """V integrates a right-hand side. D applies the weak time derivative."""
    V: np.ndarray | csr_matrix
    D: np.ndarray | csr_matrix

    @property
    def mass(self):
        return self.V @ np.ones(self.V.shape[1])

    def integrate(self, z):
        """Apply the same linear map to every feature and every sensor."""
        return (self.V @ z.reshape(len(z), -1)).reshape((-1, *z.shape[1:]))


def _shifted(values, starts, samples):
    indices = starts[:, None] + np.arange(len(values))
    return csr_matrix((np.tile(values, len(starts)), indices.ravel(),
                       np.arange(len(starts) + 1) * len(values)),
                      shape=(len(starts), samples))


@lru_cache(maxsize=24)
def time_tests(samples, dt, kind, width, stride, degree=4):
    """Build tests on a uniform grid. Width and stride count intervals.

    Integration by parts gives D = -dt * psi'. Endpoint weights vanish
    for degree >= 2. Cholesky whitening applies to both sides.
    """
    if dt <= 0 or width < 4 or width % 2 or width >= samples or stride < 1:
        raise ValueError("Use an even window width below the number of samples")
    if not isinstance(degree, (int, np.integer)) or degree < 1:
        raise ValueError("The test exponent must be a positive integer")
    starts = np.arange(0, samples - width, stride)
    if kind == "fd":
        starts = np.arange(samples - 2)
        return Tests(_shifted([0., 1., 0.], starts, samples),
                     _shifted(np.array([-1., 0., 1.]) / (2 * dt), starts, samples))
    if kind == "polynomial":
        # Cubic local regression. Estimate both the field and the derivative.
        values, slopes = [savgol_coeffs(width + 1, 3, deriv=j, delta=dt, use="dot")
                          for j in (0, 1)]
        return Tests(_shifted(values, starts, samples), _shifted(slopes, starts, samples))
    if kind == "box":
        values = np.full(width + 1, dt, dtype=float)
        values[[0, -1]] /= 2
        changes = np.zeros_like(values)
        changes[[0, -1]] = [-1., 1.]
        return Tests(_shifted(values, starts, samples), _shifted(changes, starts, samples))
    if kind not in ("weak", "wsindy"):
        raise ValueError(f"Unknown temporal test {kind}")

    s = np.arange(-width // 2, width // 2 + 1) / (width / 2)
    psi = (1 - s**2)**degree
    dpsi = -2 * degree * s * (1 - s**2)**(degree - 1) / (width * dt / 2)
    if degree == 1:
        # Use the one-sided derivatives inside the support. Trapezoidal
        # quadrature gives their endpoint samples half the interior weight.
        dpsi[[0, -1]] *= .5
    V = _shifted(dt * psi, starts, samples)
    D = _shifted(-dt * dpsi, starts, samples)
    if kind == "weak":
        return Tests(V, D)

    # This is the covariance of derivative noise up to a common scale.
    # Noise in the library introduces additional terms that it omits.
    chol = np.linalg.cholesky((D @ D.T).toarray())
    return Tests(solve_triangular(chol, V.toarray(), lower=True),
                 solve_triangular(chol, D.toarray(), lower=True))


@lru_cache(maxsize=12)
def inverse_stiffness(size):
    """Inverse of the dimensionless interior stiffness on a uniform mesh."""
    off = np.diag(np.ones(size - 1), 1)
    A = 2 * np.eye(size) - off - off.T
    return np.linalg.solve(A, np.eye(size))


def transform(values, mass, mode):
    """Transform a time-by-space array, with optional trailing feature axes."""
    if mode not in ("raw", "time", "space", "both"):
        raise ValueError(f"Unknown residual transform {mode}")
    shape = values.shape
    if mode in ("time", "both"):
        flat = values.reshape(len(mass), -1)
        if mass @ mass <= 0:
            raise ValueError("No constant component to remove")
        values = (flat - np.outer(mass, (mass @ flat) / (mass @ mass))).reshape(shape)
    if mode in ("space", "both"):
        G = inverse_stiffness(shape[1])
        values = np.einsum("ij,tj...->ti...", G, values)
    return values


def nodal_mean(u):
    """Interior rows of the P1 mass matrix divided by mesh spacing."""
    return (u[:, :-2] + 4 * u[:, 1:-1] + u[:, 2:]) / 6


def remove_drift(values, tests, trends):
    """Remove the span of both the integrated and differentiated trends.

    The constant trend has zero derivative. For uniform translated bumps the
    derivative of a linear trend is proportional to the integrated constant.
    Use the numerical column space so dependent directions count only once.
    """
    basis = np.column_stack((tests.V @ trends, tests.D @ trends))
    U, s, _ = np.linalg.svd(basis, full_matrices=False)
    Q = U[:, s > 1e-10 * s[0]]
    if Q.shape[1] >= len(values):
        raise ValueError("No temporal contrasts remain")
    flat = values.reshape(len(values), -1)
    return (flat - Q @ (Q.T @ flat)).reshape(values.shape)


def heat_library(u, h, tests, source=None, mode="raw", trends=None):
    """Build Y and X for u_t = alpha u_xx - kappa u + eta s + c u_x.

    The forcing is measured separately in simulations. Field measurements
    alone supply the diffusion, reaction and advection terms.
    """
    if u.ndim != 2 or u.shape[1] < 3 or len(u) != tests.V.shape[1] or h <= 0:
        raise ValueError("Incompatible space-time array and test grid")
    mean = nodal_mean(u)
    terms = [np.diff(u, n=2, axis=1) / h**2, -mean]
    if source is not None:
        if source.shape != u.shape:
            raise ValueError("Forcing and field need the same grid")
        terms.append(nodal_mean(source))
    terms.append((u[:, 2:] - u[:, :-2]) / (2 * h))
    X = tests.integrate(np.stack(terms, axis=2))
    Y = tests.D @ mean
    if trends is not None:
        X = remove_drift(X, tests, trends)
        Y = remove_drift(Y, tests, trends)
    return transform(X, tests.mass, mode), transform(Y, tests.mass, mode)
