"""Fit the transport law on one run and solve for temperatures on another.

Inputs are gradients in K/m. All distances and times are in metres and seconds.
"""
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import weak

DATA = Path(__file__).resolve().parents[1] / "data"
DIGESTS = {
    "al26.csv": "1daf8a10f91a8ba1f81c11306c3d5d937c43921994df0f7cfab7ee3d72599e12",
    "al28.csv": "47139403b40a3440009911a144214ff5b7ca5ab637a7adb69fabb7590db615cb",
    "br26.csv": "d2a62f809b7ea7cb3534a2c3dc2ad52651438bd8ec99d7da6beb6a283d028e44",
    "br29.csv": "98f352d812aaf9e020a3da707bd94dc5c2dfb7bb6e385959b66e207bfa1ec43a",
    "Cu_isol.txt": "e8f3d46b126a912ee30e69a8bf8dc8592a8232138d65179be504b90794f27d43",
    "Cu_vent.txt": "2cf0b999d5541dfc315ead5a8340e272a89cd0315bca93a2ae5455850cd535eb",
}


@dataclass(frozen=True)
class Pair:
    material: str
    train: str
    test: str
    h: float
    reference: float
    steps: int  # time steps per measurement interval


PAIRS = (
    Pair("Aluminum", "al26.csv", "al28.csv", 0.0127, 130 / (2810 * 960), 5),
    Pair("Brass", "br26.csv", "br29.csv", 0.0127, 115 / (8500 * 380), 5),
    Pair("Copper", "Cu_isol.txt", "Cu_vent.txt", 0.015, 117e-6, 1),
)
MODES = ("raw", "time", "space", "both")
START = np.log([.2, .5, 1., 2., .25, .25, .25, .25])


def load(name):
    """Use only the uniformly spaced section of each rod."""
    path = DATA / name
    if sha256(path.read_bytes()).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected data in {name}")
    if name.startswith("Cu"):
        # Skip the index and the first probe. See Ballenegger, Figs. 3 and 4.
        table = np.loadtxt(path, delimiter=";", usecols=[1, *range(3, 10)])
    else:
        table = np.loadtxt(path, delimiter=",", skiprows=1)
    return table[:, 0], table[:, 1:]


def rms(z):
    return float(np.sqrt(np.mean(np.square(z))))


def chord(u):
    """Linearly interpolate the two measured endpoints."""
    weights = np.linspace(0, 1, u.shape[1])
    return u[:, :1] * (1 - weights) + u[:, -1:] * weights


def matrices(nodes, h):
    """Consistent linear element mass matrix and unscaled edge differences."""
    D = np.diff(np.eye(nodes), axis=0)
    diag = np.full(nodes, 4.)
    diag[[0, -1]] = 2.
    off = np.diag(np.ones(nodes - 1), 1)
    M = (np.diag(diag) + off + off.T) * (h / 6)
    return M, D


@dataclass(frozen=True)
class Linear:
    alpha: float

    def __call__(self, g):
        return self.alpha * g

    def slope(self, g):
        return np.full_like(g, self.alpha, dtype=float)


@dataclass(frozen=True)
class Network:
    """Two bias-free layers with positive weights keep the flux increasing."""
    ref: float
    scale: float
    a: np.ndarray
    b: np.ndarray
    evaluations: int = 0

    def hidden(self, g):
        return np.tanh(np.asarray(g)[..., None] * self.a / self.scale)

    def __call__(self, g):
        return self.ref * self.scale * (self.hidden(g) @ self.b)

    def slope(self, g):
        return self.ref * ((1 - self.hidden(g)**2) @ (self.a * self.b))

    def jacobian(self, g):
        """Derivatives with respect to the log weights in optimizer order."""
        z = self.hidden(g)
        da = (1 - z**2) * (self.a * self.b) * g[..., None]
        db = self.scale * z * self.b
        return self.ref * np.concatenate((da, db), axis=-1)


class Balances:
    """Rows index time tests and columns index interior nodal hat functions."""

    def __init__(self, t, u, h, seconds=60, *, tests=None):
        dt = np.diff(t)
        if (len(t) < 2 or u.ndim != 2 or len(u) != len(t) or u.shape[1] < 3
                or h <= 0 or dt[0] <= 0 or not np.allclose(dt, dt[0])
                or not np.isfinite(u).all()):
            raise ValueError("Expected finite profiles on a uniform grid")
        self.dt, self.h = dt[0], h
        self.tests = tests
        self.g = np.diff(u, axis=1) / h
        self.scale = rms(self.g)
        mean = weak.nodal_mean(u)
        if tests is None:
            # The original integral baseline keeps a shorter final window.
            width = round(seconds / self.dt)
            if width < 1 or not np.isclose(width * self.dt, seconds):
                raise ValueError("Choose a whole number of sampling intervals")
            self.starts = np.arange(0, len(t) - 1, width)
            self.ends = np.minimum(self.starts + width, len(t) - 1)
            self.d = t[self.ends] - t[self.starts]
            self.Y = mean[self.ends] - mean[self.starts]
        else:
            self.d = tests.mass
            self.Y = tests.D @ mean
        self.X = self.transport(self.g)
        self.G = weak.inverse_stiffness(u.shape[1] - 2)

    def integral(self, values):
        """Integrate in time, retaining the axes for sensors and parameters."""
        if self.tests is not None:
            return self.tests.integrate(values)
        increments = (values[1:] + values[:-1]) * (self.dt / 2)
        return np.add.reduceat(increments, self.starts, axis=0)

    def transport(self, edge_values):
        return self.integral(np.diff(edge_values, axis=1)) / self.h

    def transform(self, R, mode):
        return weak.transform(R, self.d, mode)

    def residual(self, law, mode="raw"):
        return self.transform(self.Y - self.transport(law(self.g)), mode)

    def linear_coefficient(self, mode):
        x = self.transform(self.X, mode)
        y = self.transform(self.Y, mode)
        if np.linalg.norm(x) <= 1e-12 * np.linalg.norm(self.X):
            raise ValueError("No identifiable coefficient under this loss")
        return float(np.sum(x * y) / np.sum(x * x))

    def fit_linear(self, mode):
        alpha = self.linear_coefficient(mode)
        if alpha <= 0:
            raise ValueError("The unrestricted estimate is not diffusive")
        return Linear(alpha)

    def fit_network(self, ref, mode, start=START):
        y = self.transform(self.Y, mode)
        norm = rms(y)
        if self.scale <= 0 or norm <= 0:
            raise ValueError("Need a nonzero gradient scale and response")

        def model(log_weights, evaluations=0):
            a, b = np.split(np.exp(log_weights), 2)
            return Network(ref, self.scale, a, b, evaluations)

        def residual(p):
            return self.residual(model(p), mode).ravel() / norm

        def jac(p):
            # Weight derivatives commute with the linear residual transform.
            J = self.transport(model(p).jacobian(self.g))
            cols = [self.transform(col, mode).ravel() for col in np.moveaxis(J, 2, 0)]
            return -np.column_stack(cols) / norm

        fit = least_squares(residual, start, jac=jac, bounds=(-7, 4),
                            ftol=1e-7, max_nfev=4000)
        if not fit.success:
            raise RuntimeError(fit.message)
        return model(fit.x, fit.nfev)


def predict(t, initial, boundary, h, law, steps):
    """Compute all interior temperatures from the initial state and both boundary records."""
    if (len(t) < 2 or steps < 1 or h <= 0 or len(initial) < 3 or boundary.shape != (len(t), 2)
            or np.any(np.diff(t) <= 0)
            or not np.allclose(initial[[0, -1]], boundary[0])):
        raise ValueError("Inconsistent initial profile, boundary or grid")
    M, D = matrices(len(initial), h)
    DI = D[:, 1:-1]
    result = np.empty((len(t), len(initial)))
    result[0] = initial
    u = result[0].copy()
    # With a constant diffusivity the two small update matrices are fixed.
    if isinstance(law, Linear) and np.all(np.diff(t) == t[1] - t[0]):
        K = M[1:-1] + (t[1] - t[0]) * law.alpha / (h * steps) * (DI.T @ D)
        interior = K[:, 1:-1]
        propagate = np.linalg.solve(interior, M[1:-1])
        edge = np.linalg.solve(interior, K[:, [0, -1]])
        for i in range(len(t) - 1):
            for j in range(1, steps + 1):
                ends = boundary[i] + (j / steps) * (boundary[i + 1] - boundary[i])
                u[1:-1] = propagate @ u - edge @ ends
                u[[0, -1]] = ends
            result[i + 1] = u
        return result

    for n, duration in enumerate(np.diff(t)):
        tau = duration / steps
        for j in range(1, steps + 1):
            # Both moving endpoints contribute to the mass term.
            v = u.copy()
            v[[0, -1]] = boundary[n] + (j / steps) * (boundary[n + 1] - boundary[n])

            def equation(z):
                return M[1:-1] @ (z - u) + tau * (DI.T @ law(D @ z / h))

            for _ in range(50):
                r = equation(v)
                if np.max(np.abs(r)) < 1e-12:
                    break
                J = M[1:-1, 1:-1] + (tau / h) * (DI.T * law.slope(D @ v / h)) @ DI
                delta = np.linalg.solve(J, r)
                factor = 1.
                while factor >= 1e-8:
                    trial = v.copy()
                    trial[1:-1] -= factor * delta
                    update = equation(trial)
                    if update @ update < r @ r:
                        v = trial
                        break
                    factor /= 2
                else:
                    raise RuntimeError("Newton line search stalled")
            else:
                raise RuntimeError("Newton iteration did not converge")
            u = v
        result[n + 1] = u
    return result


def windows(pair, kind="wsindy", width=120, stride=30):
    """Use all calibration channels. No test temperatures are read."""
    t, u = load(pair.train)
    if kind == "disjoint":
        return Balances(t, u, pair.h, seconds=width)
    dt = t[1] - t[0]
    if width % dt or stride % dt:
        raise ValueError("Both durations must be multiples of the sampling interval")
    tests = weak.time_tests(len(t), dt, kind, int(width / dt), int(stride / dt))
    return Balances(t, u, pair.h, tests=tests)


def estimate(pair, *, legacy=False):
    """Retain a negative unconstrained estimate, but do not integrate it."""
    rows = windows(pair, "disjoint", 60) if legacy else windows(pair)
    laws = {"reference": Linear(pair.reference)}
    for mode in MODES:
        laws["linear_" + mode] = Linear(rows.linear_coefficient(mode))
    for mode in ("raw", "both"):
        laws["network_" + mode] = rows.fit_network(pair.reference, mode)
    return rows, laws


def score(predicted, measured):
    error = (predicted - measured)[1:, 1:-1]
    return {"rmse_C": rms(error), "mae_C": float(np.mean(np.abs(error)))}


def unphysical(alpha):
    return {"alpha_mm2_s": alpha * 1e6, "rmse_C": None, "mae_C": None,
            "reason": "Nonpositive fitted diffusivity"}


def evaluate(pair, rows, laws, refine=True):
    """Hold the fitted laws fixed when refining the time step."""
    t, u = load(pair.test)
    inputs = (t, u[0], u[:, [0, -1]], pair.h)
    curves = {"chord": chord(u)}
    metrics = {"chord": score(curves["chord"], u)}
    for key, law in laws.items():
        if isinstance(law, Linear) and law.alpha <= 0:
            metrics[key] = unphysical(law.alpha)
            continue
        curves[key] = predict(*inputs, law, pair.steps)
        item = score(curves[key], u)
        mode = key.split("_")[-1] if key != "reference" else "raw"
        item["relative_training_residual"] = (rms(rows.residual(law, mode))
                                              / rms(rows.transform(rows.Y, mode)))
        if isinstance(law, Linear):
            item["alpha_mm2_s"] = law.alpha * 1e6
        else:
            item.update(slope0_mm2_s=float(law.slope(0.) * 1e6),
                        scale_K_m=law.scale, ref_m2_s=law.ref,
                        a=law.a.tolist(), b=law.b.tolist(), nfev=law.evaluations)
        if refine:
            fine = predict(*inputs, law, pair.steps * 2)
            item["refined_rmse_C"] = score(fine, u)["rmse_C"]
        metrics[key] = item
    return curves, metrics


def linear_control(pair, rows, mode):
    alpha = rows.linear_coefficient(mode)
    if alpha <= 0:
        return unphysical(alpha)
    t, v = load(pair.test)
    pred = predict(t, v[0], v[:, [0, -1]], pair.h, Linear(alpha), pair.steps)
    return dict(alpha_mm2_s=alpha * 1e6, **score(pred, v))


def sensitivity(pair, rows, scores):
    """Vary the window, the initial weights and the direction of transfer."""
    t, u = load(pair.test)

    def evaluate_network(model):
        prediction = predict(t, u[0], u[:, [0, -1]], pair.h, model, pair.steps)
        return score(prediction, u)["rmse_C"]

    widths = {}
    for duration in (60, 120, 240):
        # Keep the 30 s stride and all optimization settings fixed.
        alternate = windows(pair, width=duration)
        widths[str(duration)] = linear_control(pair, alternate, "both")
        widths[str(duration)]["network_rmse_C"] = (
            scores["network_both"]["rmse_C"] if duration == 120
            else evaluate_network(alternate.fit_network(pair.reference, "both")))
    starts = {"1": scores["network_both"]["rmse_C"]}
    for k in (.5, 2):
        # Rescaling (ka, b/k) preserves the initial slope at zero.
        init = START + np.repeat([1., -1.], 4) * np.log(k)
        starts[str(k)] = evaluate_network(rows.fit_network(pair.reference, "both", init))
    shared = evaluate_network(rows.fit_network(50e-6, "both"))
    reverse = replace(pair, train=pair.test, test=pair.train)
    back = windows(reverse)
    network = back.fit_network(pair.reference, "both")
    _, other = evaluate(reverse, back, {"network_both": network}, refine=False)
    other["linear_both"] = linear_control(reverse, back, "both")
    return dict(widths_s=widths, initial_scale=starts, shared_scale_rmse_C=shared, reverse=other)


def study(pair, *, checks=True):
    """Single-term calibration, available controls and the 60 s reference analysis."""
    rows, laws = estimate(pair)
    curves, report = evaluate(pair, rows, laws, refine=checks)
    report["linear_controls"] = {
        kind: linear_control(pair, windows(pair, kind), "raw")
        for kind in ("fd", "polynomial", "box", "weak")
    }
    old_rows, old_laws = estimate(pair, legacy=True)
    _, report["disjoint_60s"] = evaluate(pair, old_rows, old_laws, refine=False)
    if checks:
        report["sensitivity"] = sensitivity(pair, rows, report)
    return laws, curves, report


def gradient_coverage(pair):
    """Describe the measured test gradients only after predicting the test run."""
    g_train, g_test = [np.diff(load(name)[1], axis=1) / pair.h for name in (pair.train, pair.test)]
    low, high = map(float, (g_train.min(), g_train.max()))
    # Exclude round-off differences between repeated decimal readings.
    outside = (g_test < low - 1e-8) | (g_test > high + 1e-8)
    return dict(train_K_m=[low, high], test_K_m=[float(g_test.min()), float(g_test.max())],
                outside=int(outside.sum()), total=int(outside.size),
                fraction=float(outside.mean()))
