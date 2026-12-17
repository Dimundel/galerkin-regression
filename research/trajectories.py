"""Four heat equations observed on a coarse grid, with known analytic solutions."""
from dataclasses import dataclass

import numpy as np

from . import weak
from .heat import matrices, rms
from .selection import GRID, fit, scales

# These are the four heat entries in the pointwise catalogue, restricted to 1D.
FAMILIES = ("heat_ideal_free", "heat_ideal_driven", "heat_loss_free", "heat_loss_driven")
ADJUSTMENTS = ("time", "space", "both")
METHODS = ("fd", "polynomial", "box", "weak", "wsindy", *ADJUSTMENTS)
# Equal-mass time tests reduce the offset projection to ordinary demeaning.
CENTERED = {"fd_center": "fd", "weak_center": "weak"}
# Relative white noise, then the SD of a fixed shift at each channel.
CONDITIONS = {"clean": (0., 0.), "one": (.01, 0.), "five": (.05, 0.),
              "shift": (.01, .05), "drift": (.01, .05)}
# A time-dependent calibration error is a negative control used only at test time.
PRIMARY = ("clean", "one", "five", "shift")
SPLITS = {"validation": (6_100_000, 24), "test": (7_200_000, 64),
          "drift_check": (8_300_000, 64)}
NODES, SAMPLES, WIDTH, STRIDE = 8, 401, 40, 10


@dataclass(frozen=True)
class Field:
    t: np.ndarray
    x: np.ndarray
    u: np.ndarray
    source: np.ndarray
    beta: np.ndarray


def solution(x, t, beta, initial, forcing):
    """Sine series on the unit interval with a cosine drive for each mode.

    The response is evaluated analytically, independently of the spatial
    discretization and integrator used later for prediction.
    """
    alpha, kappa, eta, drift = beta
    if drift != 0:
        raise ValueError("The reference solution has no advection")
    k = np.pi * np.arange(1, len(initial) + 1)
    basis = np.sin(np.outer(k, x))
    basis[:, [0, -1]] = 0.
    rate = alpha * k**2 + kappa
    omega = k / 2
    arg = np.outer(t, omega)
    decay = np.exp(-np.outer(t, rate))
    drive = forcing * np.cos(arg)
    response = forcing * (rate * (np.cos(arg) - decay) + omega * np.sin(arg))
    amplitudes = initial * decay + eta * response / (rate**2 + omega**2)
    return Field(t, x, amplitudes @ basis, drive @ basis, beta)


def sample(family, seed, nodes=NODES):
    """Draw two experiments with the same coefficients and different data."""
    if family not in FAMILIES:
        raise ValueError(family)
    rng = np.random.default_rng(seed)
    alpha, loss = rng.uniform(.014, .08), rng.uniform(.3, 1.2)
    beta = np.array([alpha, loss if "loss" in family else 0., float("driven" in family), 0.])
    x, t = np.linspace(0, 1, nodes), np.linspace(0, 4, SAMPLES)
    amplitudes = rng.uniform(.5, 1.5, (2, 2, 3)) * rng.choice([-1., 1.], (2, 2, 3))
    return tuple(solution(x, t, beta, initial, drive) for initial, drive in amplitudes)


def observe(field, seed, condition):
    # Reuse the realization of white noise when studying the effect of offsets.
    rng = np.random.default_rng(seed + 11_000_000)
    # Additional offset levels for the sensitivity curve keep white noise at 1%.
    white, offset = CONDITIONS[condition] if isinstance(condition, str) else (.01, condition)
    noise = white * rng.standard_normal(field.u.shape)
    pattern = offset * rng.standard_normal(len(field.x))
    if condition == "drift":
        ramp = field.t - field.t.mean()
        noise += np.outer(ramp / rms(ramp), pattern)
    else:
        noise += pattern
    return field.u + rms(field.u) * noise


def experiments(split, nodes=NODES):
    base, count = SPLITS[split]
    for index, family in enumerate(FAMILIES):
        for run in range(count):
            seed = base + 1000 * index + run
            calibration, second = sample(family, seed, nodes)
            yield family, seed, calibration, second


def design(t, h, observed, source, method, width=WIDTH):
    """Keep the spatial library fixed across all regression procedures."""
    if method not in (*METHODS, *CENTERED, "affine"):
        raise ValueError(method)
    if not np.allclose(np.diff(t), t[1] - t[0]):
        raise ValueError("Uniform sampling required")
    name = "wsindy" if method in (*ADJUSTMENTS, "affine") else CENTERED.get(method, method)
    tests = weak.time_tests(len(t), t[1] - t[0], name, width, STRIDE)
    mode = method if method in ADJUSTMENTS else "raw"
    trends = np.column_stack((np.ones_like(t), t - t.mean())) if method == "affine" else None
    X, Y = weak.heat_library(observed, h, tests, source, mode, trends)
    if method in CENTERED:
        # Form a separate mean for each interior node and each predictor.
        X = X - X.mean(axis=0)
        Y = Y - Y.mean(axis=0)
    x, y = X.reshape(-1, X.shape[2]), Y.ravel()
    # Scale the output by its projection on the full library. Otherwise
    # derivative noise alone can inflate the threshold for finite differences.
    sx, _ = scales(x, y)
    z = x / sx
    fitted = z @ np.linalg.lstsq(z, y, rcond=1e-10)[0]
    return x, y, (sx, rms(fitted) or 1.)


def calibrate():
    """Choose one STLSQ cutoff per method, shared across all noise settings."""
    counts = {m: np.zeros(len(GRID), dtype=int) for m in METHODS}
    for _, seed, train, _ in experiments("validation"):
        truth = train.beta != 0.
        for noise in PRIMARY:
            u = observe(train, seed, noise)
            for m in METHODS:
                args = design(train.t, train.x[1], u, train.source, m)
                for j, cutoff in enumerate(GRID):
                    _, support = fit(*args, "stlsq", cutoff)
                    counts[m][j] += np.array_equal(support, truth)
    return ({m: float(GRID[np.argmax(v)]) for m, v in counts.items()},
            {m: v.tolist() for m, v in counts.items()})


def predict(field, coefficients):
    """Solve all candidate equations on the independent second run.

    Crank–Nicolson, zero Dirichlet boundaries. Only the initial state, grid
    and recorded forcing enter this calculation. No true coefficients enter.
    """
    b = np.atleast_2d(coefficients)
    h, step = field.x[1], field.t[1]
    mass, diff = matrices(len(field.x), h)
    M = mass[1:-1, 1:-1] / h
    K = (diff.T @ diff)[1:-1, 1:-1] / h**2
    upper = np.diag(np.ones(len(M) - 1), 1)
    gradient = (upper - upper.T) / (2 * h)
    operator = (-b[:, 0, None, None] * K - b[:, 1, None, None] * M
                + b[:, 3, None, None] * gradient)
    lhs = M - .5 * step * operator
    transition = np.linalg.solve(lhs, M + .5 * step * operator)
    drive = np.linalg.solve(lhs, b[:, 2, None, None] * step * M)
    values = np.zeros((len(b), len(field.t), len(field.x)))
    values[:, 0] = field.u[0]
    for i, forcing in enumerate((field.source[1:, 1:-1] + field.source[:-1, 1:-1]) / 2):
        previous = values[:, i, 1:-1, None]
        values[:, i + 1, 1:-1] = (transition @ previous)[..., 0] + drive @ forcing
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite trajectory")
    return values


def evaluate(thresholds, *, nodes=NODES, settings=tuple(CONDITIONS), width=WIDTH,
             methods=METHODS, split="test"):
    """Run each matched comparison and retain its coefficients and errors."""
    records = []
    for family, seed, train, second in experiments(split, nodes):
        batch, fits = [], []
        beta = train.beta
        for noise in settings:
            u = observe(train, seed, noise)
            for m in methods:
                args = design(train.t, train.x[1], u, train.source, m, width)
                coef, chosen = fit(*args, "stlsq", thresholds[m])
                fits.append(coef)
                batch.append(dict(family=family, seed=seed, condition=noise, method=m,
                                  exact=int(np.array_equal(chosen, beta != 0)),
                                  alpha=float(beta[0]), kappa=float(beta[1]), eta=int(beta[2]),
                                  **dict(zip(("a_hat", "k_hat", "eta_hat", "c_hat"), coef.tolist())),
                                  alpha_error=float(abs(coef[0] / beta[0] - 1))))
        predictions = predict(second, fits)[:, 1:, 1:-1]
        target = second.u[1:, 1:-1]
        errors = np.linalg.norm(predictions - target, axis=(1, 2)) / np.linalg.norm(target)
        for row, error in zip(batch, errors):
            row["forecast_error"] = float(error)
        records.extend(batch)
    return records


def aggregate(records):
    """All errors are per independent initial-value problem, never per node."""
    scores = {}
    for key in CONDITIONS:
        condition = [r for r in records if r["condition"] == key]
        if not condition:
            continue
        scores[key] = {}
        for method in (*METHODS, *CENTERED, "affine"):
            rows = [r for r in condition if r["method"] == method]
            if not rows:
                continue
            scores[key][method] = dict(
                n=len(rows), exact=sum(r["exact"] for r in rows),
                nonpositive_alpha=sum(r["a_hat"] <= 0. for r in rows),
                alpha_median=float(np.median([r["alpha_error"] for r in rows])),
                forecast_median=float(np.median([r["forecast_error"] for r in rows])),
                forecast_q90=float(np.quantile([r["forecast_error"] for r in rows], .9)),
                by_family={f: sum(r["exact"] for r in rows if r["family"] == f)
                           for f in FAMILIES})
    return scores


def offset_energy(observed, h, tests, sd, spatial=False):
    """Expected squared shift in the diffusion column divided by its energy.

    Condition on the record before adding the independent channel shifts.
    For a row vector of shifts with covariance sd² I, the output energy of
    the spatial operator L is sd² ||L||²_F. The time factor is ||V 1||².
    """
    spatial_map = np.diff(np.eye(observed.shape[1]), n=2, axis=1) / h**2
    if spatial:
        spatial_map = spatial_map @ weak.inverse_stiffness(spatial_map.shape[1])
    column = tests.V @ (observed @ spatial_map)
    shift = sd**2 * np.sum(tests.mass**2) * np.sum(spatial_map**2)
    return float(shift / np.sum(column**2))


def offset_diagnostics():
    """A conditional expectation per calibration record, with 1% white noise."""
    data = []
    for family, seed, field, _ in experiments("test"):
        observed = observe(field, seed, "one")
        sd = CONDITIONS["shift"][1] * rms(field.u)
        row = dict(family=family, seed=seed)
        for name in ("fd", "weak", "wsindy", "space"):
            kind = "wsindy" if name == "space" else name
            tests = weak.time_tests(len(field.t), field.t[1], kind, WIDTH, STRIDE)
            row[name] = offset_energy(observed, field.x[1], tests, sd, name == "space")
        data.append(row)
    return data


def mesh_comparison(cutoff, grids=(8, 15, 29), split="test"):
    """Keep the solver fixed and exchange exact and estimated parameters.

    Using the analytic field for both fitting and scoring avoids generating
    data with the same discrete operator that will later be fitted.
    """
    records = []
    for nodes in grids:
        for family, seed, calibration, second in experiments(split, nodes):
            args = design(calibration.t, calibration.x[1], calibration.u,
                          calibration.source, "wsindy")
            model, selected = fit(*args, "stlsq", cutoff)
            known, estimated = predict(second, [calibration.beta, model])[:, 1:, 1:-1]
            target = second.u[1:, 1:-1]
            scale = np.linalg.norm(target)
            records.append(dict(
                nodes=nodes, family=family, seed=seed,
                exact=int(np.array_equal(selected, calibration.beta != 0)),
                alpha_error=float(abs(model[0] / calibration.beta[0] - 1)),
                true_beta_error=float(np.linalg.norm(known - target) / scale),
                fitted_beta_error=float(np.linalg.norm(estimated - target) / scale),
                solver_gap=float(np.linalg.norm(known - estimated) / scale),
            ))
    return records


def mesh_scores(records):
    """Count wins within pairs. Medians of the errors are not additive."""
    scores = {}
    for nodes in sorted({r["nodes"] for r in records}):
        group = [r for r in records if r["nodes"] == nodes]
        medians = {k: float(np.median([r[k] for r in group]))
                   for k in ("alpha_error", "true_beta_error", "fitted_beta_error", "solver_gap")}
        scores[str(nodes)] = dict(n=len(group), exact=sum(r["exact"] for r in group),
                                  improved=sum(r["fitted_beta_error"] < r["true_beta_error"]
                                               for r in group), **medians)
    return scores


def paired_contrast(records, condition, candidate, baseline="wsindy", draws=5000):
    """Resample matched runs within equations. Only Monte Carlo variation enters."""
    pairs = {}
    for row in records:
        if row["condition"] == condition and row["method"] in (baseline, candidate):
            pairs.setdefault((row["family"], row["seed"]), {})[row["method"]] = row
    if not pairs or any(len(group) != 2 for group in pairs.values()):
        raise ValueError("Both methods must be present for every paired run")
    rng = np.random.default_rng(99_103)
    keys = sorted(pairs)
    indices = []
    for family in FAMILIES:
        pool = [i for i, key in enumerate(keys) if key[0] == family]
        if pool:
            indices.append(rng.choice(pool, size=(draws, len(pool))))
    samples = np.column_stack(indices)
    delta = {}
    for field in ("exact", "forecast_error", "alpha_error"):
        values = np.array([[pairs[key][method][field] for key in keys]
                           for method in (candidate, baseline)])
        estimator = np.mean if field == "exact" else np.median
        raw = estimator(values, axis=1)
        bootstrap = estimator(values[0, samples], axis=1) - estimator(values[1, samples], axis=1)
        delta[field] = dict(difference=float(raw[0] - raw[1]),
                            interval=np.quantile(bootstrap, [.025, .975]).tolist())
    return delta


def sensitivity(thresholds):
    """Each control changes one choice without retuning on test trajectories."""
    methods = ("wsindy", *ADJUSTMENTS)
    common = dict.fromkeys(methods, thresholds["wsindy"])
    matched = evaluate(common, settings=("one", "shift"), methods=methods)
    mesh = evaluate(thresholds, nodes=15, settings=("clean", "five"), methods=("fd", *methods))
    windows = {str(w): aggregate(evaluate(thresholds, settings=("five", "shift"), width=w,
                                          methods=methods)) for w in (20, 80)}
    return dict(common_cutoff=aggregate(matched), fifteen_nodes=aggregate(mesh), widths=windows)
