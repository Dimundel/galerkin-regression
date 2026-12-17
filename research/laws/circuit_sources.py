"""RLC spectra and mechanical systems from the cited course projects."""
from functools import partial

import numpy as np

from .catalog import Law


RLC_SOURCE = (
    "https://github.com/minashkinvladislav/RLC.lab/blob/"
    "662dc58f8c86b44a7101105006da92dee021d41c/README.md"
)
SPRING_SOURCE = (
    "https://github.com/VseMeshkov/func-dataanalysys_interventions_lab2/blob/"
    "eb3f8662da6c41dc1d99d3631adb71d03baae830/oscillators.py"
)
# The candidate orders are fixed in both RLC variants. The task is to
# identify the elements within this library.
ALPHA = 0.65
BETA = 0.75
OMEGA_REF = 1_000.0
G = 9.80665


def _impedance(rng, rows, fractional):
    # Each row gives the real voltage for a unit complex drive with known
    # phase. Draw the frequency and phase independently for each row.
    omega = OMEGA_REF * np.exp(rng.uniform(-2.6, 2.6, rows))
    current = np.exp(1j * rng.uniform(-np.pi, np.pi, rows))
    s = 1j * omega / OMEGA_REF
    basis = np.column_stack((np.ones(rows), s, 1 / s, s ** BETA, s ** -ALPHA))
    x = (current[:, None] * basis).real
    resistance, xl, xc = rng.uniform(0.7, 2.5, 3)
    alpha, beta = (ALPHA, BETA) if fractional else (1.0, 1.0)
    inductance = xl / OMEGA_REF ** beta
    capacitance = 1 / (xc * OMEGA_REF ** alpha)
    impedance = resistance + inductance * (1j * omega) ** beta + 1 / (capacitance * (1j * omega) ** alpha)
    weights = [resistance, 0, 0, xl, xc] if fractional else [resistance, xl, xc, 0, 0]
    return x, np.array(weights), (impedance * current).real


def _oscillator(rng, rows, nonlinear, damped):
    # The oscillator and pendulum share a library. Angles up to 2.8 rad
    # help separate the sine from its linear approximation.
    position = rng.uniform(-2.8, 2.8, rows)
    velocity = rng.normal(0.0, 1.2, rows)
    frequency = rng.uniform(0.9, 2.5)
    damping = 2 * frequency * rng.uniform(0.08, 0.3) if damped else 0.0
    x = np.column_stack((position, np.sin(position), velocity, velocity * abs(velocity), position ** 3))
    weights = np.array([0.0, 0.0, -damping, 0.0, 0.0])
    weights[int(nonlinear)] = -frequency ** 2
    restoring = np.sin(position) if nonlinear else position
    return x, weights, -frequency ** 2 * restoring - damping * velocity


def _directions(rng, rows):
    directions = rng.normal(size=(rows, 3))
    return directions / np.linalg.norm(directions, axis=1)[:, None]


def _spherical(rng, rows):
    length = rng.uniform(0.7, 1.6)
    damping = rng.uniform(0.1, 0.7)
    n = _directions(rng, rows)
    r = length * n
    v = rng.normal(size=r.shape)
    v -= np.sum(v * n, axis=1)[:, None] * n
    speed2 = np.sum(v * v, axis=1)
    axis = rng.integers(3, size=rows)
    i = np.arange(rows)
    rj, vj = r[i, axis], v[i, axis]
    x = np.column_stack((axis == 2, rj * r[:, 2] / length ** 2,
                         rj * speed2 / length ** 2, vj, rj, vj * abs(vj)))
    gravity = np.array([0., 0., -G])
    acc = gravity - r * ((r @ gravity + speed2) / length ** 2)[:, None] - damping * v
    return x, np.array([-G, G, -1.0, -damping, 0., 0.]), acc[i, axis]


def _elastic(rng, rows, linear):
    omega = rng.uniform(2.2, 4.)
    length = rng.uniform(0.6, 1.5)
    damping = rng.uniform(0.12, 0.55)
    equilibrium = length + G / omega ** 2
    r = _directions(rng, rows) * rng.uniform(1., 3., rows)[:, None]
    v = rng.normal(size=r.shape)
    axis = rng.integers(3, size=rows)
    i = np.arange(rows)
    rj, vj = r[i, axis], v[i, axis]
    radius = np.linalg.norm(r, axis=1)
    x = np.column_stack((rj, rj / radius, vj, axis == 2, (axis != 2) * rj, vj * abs(vj)))
    if linear:
        acc = -G / equilibrium * r
        acc[:, 2] = -omega ** 2 * (r[:, 2] + equilibrium)
        weights = [-omega ** 2, 0., -damping, -omega ** 2 * equilibrium, omega ** 2 - G / equilibrium, 0.]
    else:
        acc = -omega ** 2 * (radius - length)[:, None] * r / radius[:, None]
        acc[:, 2] -= G
        weights = [-omega ** 2, omega ** 2 * length, -damping, -G, 0., 0.]
    acc -= damping * v
    return x, np.array(weights), acc[i, axis]


def _wilberforce(rng, rows, coupled):
    mass, inertia, stiffness, torsion = rng.uniform(0.6, 2.0, 4)
    epsilon = rng.uniform(0.3, 0.8) if coupled else 0.
    damping = rng.uniform(0.12, 0.55)
    z, angle, vz, va = rng.normal(size=(4, rows))
    vertical = rng.integers(0, 2, size=rows).astype(bool)
    velocity = np.where(vertical, vz, va)
    x = np.column_stack((vertical * z, ~vertical * angle, vertical * angle, ~vertical * z,
                         velocity, velocity * abs(velocity)))
    wz2, wt2 = stiffness / mass, torsion / inertia
    bz, bt = epsilon / (2 * mass), epsilon / (2 * inertia)
    linear_acc = (-stiffness * z - epsilon * angle / 2) / mass - damping * vz
    angular_acc = (-torsion * angle - epsilon * z / 2) / inertia - damping * va
    return x, np.array([-wz2, -wt2, -bz, -bt, -damping, 0.]), np.where(vertical, linear_acc, angular_acc)


RLC_TERMS = ("1", "s", "s⁻¹", "s⁰·⁷⁵", "s⁻⁰·⁶⁵")
OSC_TERMS = ("q", "sin(q)", "v", "v|v|", "q³")
ELASTIC_TERMS = ("rⱼ", "rⱼ/|r|", "vⱼ", "1ⱼ₌z", "1ⱼ≠z rⱼ", "vⱼ|vⱼ|")
WILBER_TERMS = ("1_z z", "1_θ θ", "1_z θ", "1_θ z", "vⱼ", "vⱼ|vⱼ|")


def _mechanics(title, formula, terms, generate, notes):
    return Law(topic=5, author="Ilya Stepanov", title=title, formula=formula, source=SPRING_SOURCE,
               notes=notes + " The cited copy of the original module is in V. Meshkov’s repository.",
               terms=terms, generate=generate)


def _rlc(fractional):
    name = "fractional elements" if fractional else "integer-order elements"
    formula = "Z=R+L(iω)ᵝ+1/[Q(iω)ᵅ]" if fractional else "Z=R+iωL+1/(iωC)"
    return Law(topic=6, author="Vladislav Minashkin", title="Series RLC circuit, " + name,
               formula=formula, source=RLC_SOURCE,
               notes="Observe Re(I·Z) for |I|=1 and a known phase, with s=iω/1000. "
                     "Both libraries use fixed orders α=0.65 and β=0.75. "
                     "Select elements at the admissible orders and estimate their coefficients.",
               terms=RLC_TERMS, generate=partial(_impedance, fractional=fractional))


LAWS = {
    "spring": _mechanics("Damped spring", "q̈=−ω²q−2ζωq̇", OSC_TERMS,
                         partial(_oscillator, nonlinear=False, damped=True), "Acceleration along one axis."),
    "spring_free": _mechanics("Undamped spring", "q̈=−ω²q", OSC_TERMS,
                              partial(_oscillator, nonlinear=False, damped=False), "Set ζ=0 in rhs_spring."),
    "pendulum": _mechanics("Planar pendulum", "θ̈=−ω₀² sin θ−γθ̇", OSC_TERMS,
                           partial(_oscillator, nonlinear=True, damped=True),
                           "Angles in radians. Linearization near zero gives the damped spring equation."),
    "spherical_pendulum": _mechanics("Spherical pendulum", "r̈=g−r(g·r+|v|²)/L²−γv",
                                    ("1ⱼ₌z", "rⱼr_z/L²", "rⱼ|v|²/L²", "vⱼ", "rⱼ", "vⱼ|vⱼ|"),
                                    _spherical, "Each row gives one Cartesian component with |r|=L and r·v=0."),
    "elastic_pendulum": _mechanics("Elastic pendulum", "r̈=−ω²(|r|−l₀)r/|r|−g e_z−γv", ELASTIC_TERMS,
                                   partial(_elastic, linear=False), "Each row gives one randomly chosen Cartesian component."),
    "linear_elastic_pendulum": _mechanics("Linearized elastic pendulum",
                                          "ẍ,ÿ: −(g/l)rⱼ−γvⱼ; z̈=−ω²(z+l)−γv_z",
                                          ELASTIC_TERMS, partial(_elastic, linear=True),
                                          "l=l₀+g/ω². Both the full and linearized equations use this library."),
    "wilberforce": _mechanics("Coupled Wilberforce pendulum", "z̈=−(kz+εθ/2)/m−γż; θ̈=−(δθ+εz/2)/I−γθ̇",
                              WILBER_TERMS, partial(_wilberforce, coupled=True),
                              "The index j selects vertical or angular acceleration for each observation."),
    "uncoupled_wilberforce": _mechanics("Uncoupled Wilberforce pendulum", "z̈=−kz/m−γż; θ̈=−δθ/I−γθ̇",
                                        WILBER_TERMS, partial(_wilberforce, coupled=False),
                                        "Both cross terms vanish when ε=0."),
    "rlc": _rlc(False),
    "fractional_rlc": _rlc(True),
}
