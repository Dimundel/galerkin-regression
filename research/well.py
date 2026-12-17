"""Check the mass balance on seven snapshots from The Well."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from .laws.euler_sources import MASS_TERMS
from .selection import METHODS, fit, relative, scales


def fields():
    path = Path(__file__).resolve().parents[1] / "data" / "well_sample.npz"
    if sha256(path.read_bytes()).hexdigest() != "4d1a3e3c99b6a08388f9951b87cacd9e064699c9a9754e53f8f63b8070c704f1":
        raise ValueError("Unexpected checksum for The Well sample")
    with np.load(path, allow_pickle=False) as data:
        rho, mx, my = np.moveaxis(data["conserved"][..., :3], -1, 0)
        x, y, t = data["x"], data["y"], data["time"]
        pressure = data["pressure"]
    u, v = mx / rho, my / rho
    rho_x, rho_y = np.gradient(rho, x, y, axis=(1, 2))
    ux = np.gradient(u, x, axis=1)
    div = ux + np.gradient(v, y, axis=2)
    lap = np.gradient(rho_x, x, axis=1) + np.gradient(rho_y, y, axis=2)
    design = np.stack((u * rho_x + v * rho_y, rho * div, lap, np.gradient(pressure, x, axis=1),
                       rho_x, div, rho, ux), axis=-1)
    derivative = np.gradient(rho, t, axis=0)
    flux = -np.gradient(mx, x, axis=1) - np.gradient(my, y, axis=2)
    # Discard two boundary cells on each side for the second derivatives.
    interior = (slice(None), slice(2, -2), slice(2, -2))
    return t, design[interior], derivative[interior], flux[interior]


def compare(thresholds):
    t, features, target, flux = fields()
    x = features[[1, 2]].reshape(-1, len(MASS_TERMS))
    y = target[[1, 2]].ravel()
    late, ref = features[5], target[5]
    maps = {"flux": flux[5], "expanded": -late[..., 0] - late[..., 1]}
    weights = {}
    for method in METHODS:
        coef, _ = fit(x, y, scales(x, y), method, thresholds[method])
        maps[method] = late @ coef
        weights[method] = coef.tolist()
    result = dict(terms=list(MASS_TERMS), train_times=t[[1, 2]].tolist(),
                  test_time=float(t[5]), coefficients=weights,
                  errors={k: relative(ref, field) for k, field in maps.items()})
    return result, ref, maps
