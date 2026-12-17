"""Physical fluxes for the three-dimensional ideal-gas Euler equations."""

from numbers import Integral

import numpy as np


def _check_gamma(gamma):
    if not np.isfinite(gamma) or gamma <= 1:
        raise ValueError("gamma must be finite and greater than 1")


def _check_axis(axis):
    if not isinstance(axis, Integral) or isinstance(axis, bool) or axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1 or 2")


def _as_state(state):
    state = np.asarray(state, dtype=np.float64)
    if state.ndim < 1 or state.shape[-1] != 5 or state.size == 0:
        raise ValueError("Expected five state variables on the last axis")
    if not np.all(np.isfinite(state)):
        raise ValueError("Nonfinite state")
    return state


def _check_positive(primitive):
    if np.any(primitive[..., 0] <= 0):
        raise ValueError("Density must be positive in every cell")
    if np.any(primitive[..., 4] <= 0):
        raise ValueError("Pressure must be positive in every cell")


def primitive_to_conservative(primitive, gamma=1.4):
    """Convert (rho, u, v, w, p) to (rho, rho*u, rho*v, rho*w, E)."""
    _check_gamma(gamma)
    primitive = _as_state(primitive)
    _check_positive(primitive)
    rho = primitive[..., 0]
    velocity = primitive[..., 1:4]
    conservative = np.empty_like(primitive)
    conservative[..., 0] = rho
    with np.errstate(over="ignore", invalid="ignore"):
        conservative[..., 1:4] = rho[..., None] * velocity
        conservative[..., 4] = (
            primitive[..., 4] / (gamma - 1)
            + 0.5 * rho * np.sum(velocity**2, axis=-1)
        )
    return _as_state(conservative)


def conservative_to_primitive(conservative, gamma=1.4):
    """Recover the primitive variables and reject nonphysical states."""
    _check_gamma(gamma)
    conservative = _as_state(conservative)
    rho = conservative[..., 0]
    if np.any(rho <= 0):
        raise ValueError("Density must be positive in every cell")
    primitive = np.empty_like(conservative)
    primitive[..., 0] = rho
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        primitive[..., 1:4] = conservative[..., 1:4] / rho[..., None]
        kinetic = 0.5 * np.sum(
            conservative[..., 1:4] * primitive[..., 1:4], axis=-1
        )
        primitive[..., 4] = (gamma - 1) * (conservative[..., 4] - kinetic)
    _as_state(primitive)
    _check_positive(primitive)
    return primitive


def _physical_flux(conservative, primitive, axis):
    normal_velocity = primitive[..., axis + 1]
    pressure = primitive[..., 4]
    result = conservative * normal_velocity[..., None]
    result[..., axis + 1] += pressure
    result[..., 4] += pressure * normal_velocity
    return result


def flux(conservative, axis, gamma=1.4):
    """Physical flux normal to an x, y or z face."""
    _check_axis(axis)
    primitive = conservative_to_primitive(conservative, gamma)
    return _physical_flux(np.asarray(conservative, dtype=np.float64), primitive, axis)
