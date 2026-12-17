"""Paired experiments with a repeated measurement or a disabled term."""
from dataclasses import dataclass

import numpy as np

from .lasso import lasso
from .laws.data import LAWS, make_sample

METHODS = ("ols", "ridge", "stlsq", "lasso")
ARMS = ("repeat", "cut")
GRID = np.r_[.001, .002, .005, np.arange(1, 21) / 100]
RIDGE = 1e-3
GRIDS = {"ridge": GRID, "stlsq": GRID, "lasso": np.geomspace(1e-5, .2, len(GRID))}


@dataclass(frozen=True)
class Trial:
    family: str
    seed: int
    x: np.ndarray
    y: np.ndarray
    repeated: np.ndarray
    cut_x: np.ndarray
    cut_y: np.ndarray
    clean_y: np.ndarray
    clean_cut: np.ndarray
    beta: np.ndarray
    column: int
    train: np.ndarray
    test: np.ndarray

    def design(self, arm):
        """Stack the training pairs without exposing the true coefficients."""
        if arm not in ARMS:
            raise ValueError(arm)
        x2, y2 = (self.x, self.repeated) if arm == "repeat" else (self.cut_x, self.cut_y)
        i = self.train
        return np.vstack((self.x[i], x2[i])), np.r_[self.y[i], y2[i]]


def generate(family, seed):
    sample = make_sample(family, seed, rows=128, noise=.06)
    clean = make_sample(family, seed, rows=128, noise=0.)
    # Couple the second noise across designs, independently of the first measurement.
    repeated = clean.y + (sample.y_do - clean.y_do)
    idx = np.random.default_rng(seed + 2_000_000).permutation(len(sample.y))
    return Trial(family, seed, sample.x, sample.y, repeated, sample.x_do, sample.y_do,
                 clean.y, clean.y_do, sample.weights, sample.intervention, idx[:96], idx[96:])


def trials(split):
    """Preserve the seed assignment and splits of the original catalogue."""
    offset, count = {"validation": (1000, 6), "test": (2000, 10)}[split]
    for i, family in enumerate(LAWS, 1):
        for j in range(count):
            yield generate(family, 100_000 * i + offset + j)


def relative(reference, estimate):
    return float(np.linalg.norm(reference - estimate) / max(np.linalg.norm(reference), 1e-14))


def scales(x, y):
    # Preserve the physical origin. Use the same scales in both designs.
    sx = np.sqrt(np.mean(x ** 2, axis=0))
    return np.where(sx > 0, sx, 1.), float(np.sqrt(np.mean(y ** 2))) or 1.


def reduced_fit(x, y, mask):
    """Fit the selected columns by least squares and leave all others at zero."""
    coef = np.zeros(x.shape[1])
    if mask.any():
        coef[mask] = np.linalg.lstsq(x[:, mask], y, rcond=1e-10)[0]
    return coef


def fit(x, y, scale, method, threshold=0.):
    """Return refitted coefficients in physical units and the selection mask."""
    sx, sy = scale
    z, response = x / sx, y / sy
    mask = np.ones(z.shape[1], dtype=bool)
    if method == "ridge":
        ridge = np.linalg.solve(z.T @ z + RIDGE * len(x) * np.eye(z.shape[1]), z.T @ response)
        mask = np.abs(ridge) >= threshold
    elif method == "lasso":
        mask = lasso(z, response, threshold) != 0.
    elif method not in ("ols", "stlsq"):
        raise ValueError(method)
    # Only STLSQ repeats selection after the refit. It can drop at most p terms.
    while True:
        coeff = reduced_fit(z, response, mask)
        if method != "stlsq":
            break
        keep = mask & (np.abs(coeff) >= threshold)
        if np.array_equal(mask, keep):
            break
        mask = keep
    return coeff * sy / sx, mask


def scale_trial(t):
    # Use only the first observation of each training pair.
    return scales(t.x[t.train], t.y[t.train])


def calibrate():
    """Maximize the number of correct supports across both validation designs."""
    counts = {name: np.zeros(len(grid), dtype=int) for name, grid in GRIDS.items()}
    for trial in trials("validation"):
        scale = scale_trial(trial)
        for arm in ARMS:
            x, y = trial.design(arm)
            for name in counts:
                for k, threshold in enumerate(GRIDS[name]):
                    _, chosen = fit(x, y, scale, name, threshold)
                    counts[name][k] += np.array_equal(chosen, trial.beta != 0)
    # Break ties toward the smaller value.
    thresholds = {"ols": 0.}
    thresholds.update({name: float(GRIDS[name][np.argmax(values)]) for name, values in counts.items()})
    return thresholds, {k: v.tolist() for k, v in counts.items()}


def clean_check(t):
    """Evaluate the unperturbed generator separately from the noisy benchmark."""
    x = t.x[t.train]
    y = t.clean_y[t.train]
    sx, sy = scales(x, y)
    fitted, _ = fit(x, y, (sx, sy), "ols")
    sv = np.linalg.svd(x / sx, compute_uv=False)
    return dict(generator_error=relative(t.clean_y, t.x @ t.beta),
                clean_ols=relative(t.clean_y[t.test], t.x[t.test] @ fitted),
                rank=int(np.count_nonzero(sv > sv[0] * 1e-10)),
                columns=len(sv), condition=float(sv[0] / sv[-1]))


def information(x, j):
    """Conditional information for coefficient j, up to 1/σ².

    Regress the selected column on the others. Scaling for this least-squares
    solve does not change the subspace onto which the column is projected.
    """
    a = x[:, j]
    others = np.delete(x, j, axis=1)
    if not np.any(a):
        raise ValueError("A zero column carries no information")
    norms = np.linalg.norm(others, axis=0)
    basis = others / np.where(norms > 0, norms, 1.)
    projected = basis @ np.linalg.lstsq(basis, a, rcond=1e-10)[0]
    norm2 = float(a @ a)
    residual2 = float(np.sum((a - projected)**2))
    return dict(q=1. - residual2 / norm2, repeat=2 * residual2, cut=(norm2 + residual2) / 2)


def check_variance(trial, repeats=256):
    """Check the variance formula with pseudoinverses and simulated noise."""
    i, j = trial.train, trial.column
    result = information(trial.x[i], j)
    if result["repeat"] <= 0:
        raise ValueError("Coefficient unidentified under repetition")
    rng = np.random.default_rng(trial.seed + 8_000_000)
    noise = rng.normal(size=(2 * len(i), repeats))
    for arm in ARMS:
        x, _ = trial.design(arm)
        norms = np.linalg.norm(x, axis=0)
        row = np.linalg.pinv(x / norms, rcond=1e-10)[j] / norms[j]
        # The estimation error is X^+ ε. The noise variance cancels when
        # dividing by the variance under the repeated design.
        result[arm + "_pinv"] = float(row @ row)
        result[arm + "_mc"] = float(np.var(row @ noise, ddof=1) * result["repeat"])
    return result


def evaluate(thresholds):
    records = []
    for trial in trials("test"):
        data = clean_check(trial)
        truth, j = trial.beta != 0, trial.column
        entry = dict(family=trial.family, seed=trial.seed, column=j, active=bool(truth[j]),
                     support=np.flatnonzero(truth).tolist(), **data)
        info = check_variance(trial)
        entry["info"] = info
        sigma = .06 * np.sqrt(np.mean(trial.clean_y**2))
        scale = scale_trial(trial)
        for arm in ARMS:
            x, y = trial.design(arm)
            entry[arm] = {}
            for name in METHODS:
                beta, chosen = fit(x, y, scale, name, thresholds[name])
                i = trial.test
                if name == "ols":
                    # Normalize both errors by the same repeated-design standard deviation.
                    error = (beta[j] - trial.beta[j]) * np.sqrt(info["repeat"]) / sigma
                    info[arm + "_sq"] = float(error**2)
                diff = trial.x[i] @ beta - trial.clean_y[i]
                other = diff[:, None] - trial.x[i] * (beta - trial.beta)
                # Disable each other term in turn at the held-out states.
                other = np.delete(other, j, axis=1)
                unseen = np.linalg.norm(other, axis=0) / np.linalg.norm(trial.clean_y[i])
                entry[arm][name] = dict(
                    support=np.flatnonzero(chosen).tolist(), beta=beta.tolist(),
                    exact=bool(np.array_equal(chosen, truth)),
                    coefficients=relative(scale[0] * trial.beta, scale[0] * beta),
                    original=relative(trial.clean_y[i], trial.x[i] @ beta),
                    unseen=float(np.mean(unseen)),
                    # The changed output can vanish. Use the original signal norm.
                    changed=float(np.linalg.norm(trial.clean_cut[i] - trial.cut_x[i] @ beta)
                                  / max(np.linalg.norm(trial.clean_y[i]), 1e-14)))
        records.append(entry)
    return records


def aggregate(records):
    """Give every trial equal weight regardless of library size."""
    stats = {}
    for method in METHODS:
        item = {}
        for arm in ARMS:
            subset = [r[arm][method] for r in records]
            item[arm] = dict(exact=sum(v["exact"] for v in subset),
                             medians={k: float(np.median([v[k] for v in subset]))
                                      for k in ("coefficients", "original", "changed", "unseen")},
                             **{k: float(np.mean([v[k] for v in subset]))
                                for k in ("coefficients", "original", "changed", "unseen")})
        delta = np.array([int(r["cut"][method]["exact"]) - int(r["repeat"][method]["exact"])
                          for r in records])
        item.update(gained=int(np.sum(delta == 1)), lost=int(np.sum(delta == -1)))
        stats[method] = item
    enabled = {(r["family"], k) for r in records for k in r["support"]}
    seen = {(r["family"], r["column"]) for r in records if r["active"]}
    splits = {}
    for label, decision in (("low", False), ("high", True)):
        sub = [r["info"] for r in records if (r["info"]["q"] > 2/3) == decision]
        if sub:
            splits[label] = dict(n=len(sub),
                predicted=float(np.mean([s["repeat"] / s["cut"] for s in sub])),
                repeat_mc=float(np.mean([s["repeat_mc"] for s in sub])),
                cut_mc=float(np.mean([s["cut_mc"] for s in sub])),
                repeat_mse=float(np.mean([s["repeat_sq"] for s in sub])),
                cut_mse=float(np.mean([s["cut_sq"] for s in sub])))
    return dict(n=len(records), families=len({r["family"] for r in records}), information=splits,
                active_cuts=sum(r["active"] for r in records),
                covered=len(seen), active_terms=len(enabled),
                full_rank=sum(r["rank"] == r["columns"] for r in records),
                clean_max=max(r["clean_ols"] for r in records),
                generator_max=max(r["generator_error"] for r in records),
                methods=stats)
