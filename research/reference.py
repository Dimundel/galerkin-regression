"""Numerical check against Messenger & Bortz, MMS 19 (2021), §3.1, Tables 1–2.

Use the published Duffing and pendulum settings. The integrator and floating
point least-squares implementation differ from those of the authors.
"""
import numpy as np
from scipy.integrate import solve_ivp

from .weak import time_tests

# Published Figure 3.1, panels (b) and (e).
DEGREES = tuple(range(1, 17))
CUTOFF = 1e-3


def library(state):
    """The 21 monomials through degree five and eight trigonometric terms."""
    q, v = state.T
    powers = [q**i * v**(d-i) for d in range(6) for i in range(d + 1)]
    trig = [f(k * a) for a in (q, v) for k in (1, 2) for f in (np.sin, np.cos)]
    return np.column_stack(powers + trig)


def _threshold(x, y, gamma):
    selected = np.ones(x.shape[1], dtype=bool)
    while True:
        z = x[:, selected]
        rhs = y
        if gamma:
            z = np.vstack((z, gamma * np.eye(z.shape[1])))
            rhs = np.r_[rhs, np.zeros(selected.sum())]
        w = np.zeros(x.shape[1])
        w[selected] = np.linalg.lstsq(z, rhs, rcond=None)[0]
        keep = np.abs(w) >= CUTOFF
        if np.array_equal(keep, selected):
            return w
        selected = keep


def _data(name, parameter, integration):
    truth = np.zeros((29, 2))
    truth[1, 0] = 1.  # q' = v
    if name == "duffing":
        initial, samples, dt = (0., 2.), 3001, .01
        width, stride, gamma = 120, 99, 0.
        truth[[1, 2, 9], 1] = [-.2, -.2, -parameter]

        def rhs(t, state):
            q, v = state
            return v, -.2 * v - .2 * q - parameter * q**3
    elif name == "pendulum":
        initial, samples, dt = (parameter * np.pi / 16, 0.), 501, .1
        width, stride, gamma = 20, 16, 1e-8
        truth[21, 1] = -1.

        def rhs(t, state):
            return state[1], -np.sin(state[0])
    else:
        raise ValueError(name)
    time = dt * np.arange(samples)
    method, rtol, atol = integration
    trajectory = solve_ivp(rhs, (0., time[-1]), initial, t_eval=time,
                           method=method, rtol=rtol, atol=atol)
    if not trajectory.success:
        raise RuntimeError(trajectory.message)
    data = trajectory.y.T
    return data, truth, (dt, width, stride, gamma)


def _score(X, Y, gamma, truth, degree):
    weights = np.column_stack([_threshold(X, y, gamma) for y in Y.T])
    error = np.linalg.norm(weights - truth) / np.linalg.norm(truth)
    return dict(degree=degree, error=float(error),
                rank=int(np.linalg.matrix_rank(X, rtol=1e-10)),
                exact=bool(np.array_equal(truth != 0, weights != 0)))


def check(integration=("RK45", 1e-10, 1e-10)):
    scores = {}
    for name, settings in (("duffing", (.01, .1, 1, 10)), ("pendulum", (1, 5, 10, 15))):
        scores[name] = {}
        systems = {p: [] for p in DEGREES}
        for parameter in settings:
            data, truth, (dt, width, stride, gamma) = _data(name, parameter, integration)
            features = library(data)
            series = scores[name][str(parameter)] = []
            for p in DEGREES:
                tests = time_tests(len(data), dt, "wsindy", width, stride, p)
                # Take the first 29 starts at the spacing specified in Table 2.
                X, Y = tests.V[:29] @ features, tests.D[:29] @ data
                series.append(_score(X, Y, gamma, truth, p))
                systems[p].append((X, Y))
        # Only the pendulum has the same coefficients across all four runs.
        if name == "pendulum":
            for key, counts in [("pooled", (29,) * 4), ("pooled_29", (8, 7, 7, 7))]:
                series = scores[name][key] = []
                for p, cases in systems.items():
                    indices = [np.rint(np.linspace(0, 28, k)).astype(int) for k in counts]
                    X, Y = [np.vstack([v[i] for v, i in zip(values, indices)])
                            for values in zip(*cases)]
                    series.append(_score(X, Y, gamma, truth, p))
    return scores
