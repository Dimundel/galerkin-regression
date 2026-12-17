"""Integrate each selected pendulum equation from the same initial state."""
import numpy as np
from scipy.integrate import solve_ivp

from .selection import ARMS, generate


def trajectory(beta, t, switch=False, tolerance=1e-10):
    """Start at rest at 1.5 rad. The switch disables only the sine term."""
    b = np.array(beta, dtype=float, copy=True)
    if switch:
        b[1] = 0.

    def rhs(time, state):
        angle, velocity = state
        terms = np.array([angle, np.sin(angle), velocity, velocity * abs(velocity), angle**3])
        return velocity, b @ terms

    sol = solve_ivp(rhs, (t[0], t[-1]), (1.5, 0.), method="DOP853", t_eval=t,
                    rtol=tolerance, atol=tolerance * .01)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[0]


def compare(records, tolerance=1e-10):
    """The fixed test switch may differ from the randomly selected training switch."""
    t = np.linspace(0., 4., 401)
    items = {}
    for entry in records:
        if entry["family"] != "pendulum":
            continue
        truth = generate("pendulum", entry["seed"]).beta
        laws = {"truth": truth, **{k: entry[k]["stlsq"]["beta"] for k in ARMS}}
        paths = {regime: {key: trajectory(beta, t, switch, tolerance)
                          for key, beta in laws.items()}
                 for regime, switch in [("original", False), ("switched", True)]}
        items[entry["seed"]] = paths
    scores = {}
    for regime in ("original", "switched"):
        scores[regime] = {}
        for arm in ARMS:
            diff = np.array([pair[regime][arm][1:] - pair[regime]["truth"][1:]
                             for pair in items.values()])
            scores[regime][arm] = float(np.sqrt(np.mean(diff**2)))
    return t, items, scores
