# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Restricted, homogeneous small-strain histories, not quadrature materials.

Stresses and moduli share a unit. Times use the unit in the rate constants.
All paths start from virgin material. The functions own no committed state:
failed local integrations and rejected equilibrium trials leave inputs intact.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .plasticity import ChabocheCombinedHardening


def _path(times, values):
    t, y = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
    if (t.ndim != 1 or len(t) < 2 or y.shape != t.shape
            or not np.isfinite([t, y]).all() or np.any(np.diff(t) <= 0)):
        raise ValueError("Supply matching finite vectors at strictly increasing times.")
    return t, y


def _integrate(rhs, times, initial, **options):
    sol = solve_ivp(rhs, (times[0], times[-1]), initial.copy(), t_eval=times, **options)
    if not sol.success or len(sol.t) != len(times) or not np.isfinite(sol.y).all():
        raise RuntimeError(f"Material integration failed: {sol.message}")
    return sol.y


@dataclass(frozen=True)
class AxialHistory:
    """Axial flow and cumulative strain, branch stresses and transverse equilibrium."""

    plastic_strain: np.ndarray
    accumulated: np.ndarray
    backstresses: np.ndarray  # shape (branch count, time count)
    transverse_strain: np.ndarray
    transverse_stress: np.ndarray
    axial_stress: np.ndarray


def norton_chaboche_uniaxial(
    hardening: ChabocheCombinedHardening, *, times, strain, viscosity, exponent,
    lateral_modes=None, balance="increment_end",
) -> AxialHistory:
    """Prescribe axial strain; solve lateral traction-free equilibrium.

    The existing Chaboche material supplies the elastic and hardening data,
    not its rate-independent return map. The overstress rate is
    (positive_part(|sigma_ax - sigma_lat - sum(X)| - Y(p))/viscosity)^exponent.
    The lateral elastic condensation maps [total axial strain, axial flow]
    to equal lateral strains. It may come from a homogeneous FE patch.

    'increment_end': interpolate all total strain components, imposing zero
    lateral stress at the end of each *mechanical* interval. 'continuous':
    impose it inside the ODE instead. Output times are mechanical stations.
    """
    if not isinstance(hardening, ChabocheCombinedHardening):
        raise TypeError("A Chaboche combined hardening material is required.")
    if balance not in ("increment_end", "continuous"):
        raise ValueError("balance must be 'increment_end' or 'continuous'.")
    if not np.isfinite([viscosity, exponent]).all() or viscosity <= 0 or exponent < 1:
        raise ValueError("Viscosity must be positive and exponent at least one.")
    t, e = _path(times, strain)
    if e[0] != 0.:
        raise ValueError("A virgin history must start at zero axial strain.")
    h = hardening
    modes = np.array([-h.poisson, h.poisson - .5])
    if lateral_modes is not None:
        supplied = np.asarray(lateral_modes, dtype=float)
        if supplied.shape != (2,) or not np.allclose(supplied, modes, rtol=1.e-8, atol=1.e-12):
            raise ValueError("Lateral modes are inconsistent with a free uniaxial patch.")
        modes = supplied
    c = np.asarray(h.backstress_moduli)
    recovery = np.asarray(h.dynamic_recovery)
    history = np.zeros((2 + len(c), len(t)))
    radial, rr, zz = np.zeros((3, len(t)))
    def trial(end_ep, e0, e1, r0, dt, start):
        r1 = modes @ [e1, end_ep]

        def rate(time, state):
            ep, p, *x = state
            if balance == "increment_end":
                diff = e0-r0 + time/dt*((e1-r1)-(e0-r0))
                drive = 2*h.shear_modulus*(diff-1.5*ep) - sum(x)
            else:
                drive = h.young*(e0 + time/dt*(e1-e0) - ep) - sum(x)
            strength = h.current_yield_stress(max(p, 0.))
            dp = (max(abs(drive)-strength, 0.)/viscosity)**exponent
            dep = np.sign(drive)*dp
            return (dep, dp, *(c*dep-recovery*x*dp))

        end = _integrate(rate, [0., dt], start, method="DOP853", max_step=dt/4,
                         rtol=2.e-10, atol=[1.e-14]*2+[1.e-10]*len(c))[:, -1]
        if balance == "continuous":
            r1 = modes @ [e1, end[0]]
        diff = 2*h.shear_modulus*(e1-r1-1.5*end[0])
        lateral = h.bulk_modulus*(e1+2*r1)-diff/3.
        return lateral, end, r1, lateral+diff

    for i, dt in enumerate(np.diff(t), 1):
        start = history[:, i-1]
        e0, e1 = e[i-1:i+1]
        r0 = radial[i-1]

        root = start[0]
        if balance == "increment_end":
            span = 2*max(abs(e1-e0), h.yield_stress/h.young)
            root = brentq(lambda ep, *args: trial(ep, *args)[0], root-span, root+span,
                          args=(e0, e1, r0, dt, start), xtol=1.e-15, rtol=1.e-13)
        rr[i], history[:, i], radial[i], zz[i] = trial(root, e0, e1, r0, dt, start)
        if abs(rr[i]) > 1.e-11*h.young or history[1, i] < start[1]-1.e-12:
            raise RuntimeError("Failed transverse equilibrium or decreasing cumulative strain.")
    return AxialHistory(history[0], history[1], history[2:], radial, rr, zz)


def abouaf_hydrostatic(*, times, pressure, initial_density, coefficient, exponent,
                       porosity_scale, porosity_slope, porosity_intercept,
                       density_threshold, porosity_cap, activation_ratio=0.,
                       density_margin=1.e-3, saturation_tol=1.e-6):
    """Isothermal hydrostatic compression: normal flow strain and relative density.

    Positive pressure is piecewise linear. Only the volumetric Abouaf term
    contributes. f(r) = scale*((1-r)/(r-threshold))**(slope*r+intercept)
    is capped; rate vanishes at saturation. Density follows d ln r = -3 d eps.
    Not a deviatoric or nonuniform powder law.
    """
    t, p = _path(times, pressure)
    params = (initial_density, coefficient, exponent, porosity_scale, porosity_slope,
              porosity_intercept, density_threshold, porosity_cap, activation_ratio,
              density_margin, saturation_tol)
    if (not np.isfinite(params).all() or np.any(p < 0.)
            or min(coefficient, porosity_scale, porosity_cap, density_margin) <= 0.
            or exponent < 1 or activation_ratio < 0.
            or not 0 < initial_density <= 1 or not 0 < saturation_tol < 1.
            or not 0 <= density_threshold < 1.-density_margin-saturation_tol):
        raise ValueError("Invalid hydrostatic compaction parameters or tensile pressure.")

    def rate(time, state):
        rho = min(1., initial_density*np.exp(-3.*state[0]))
        r = max(rho, density_threshold+density_margin)
        if 1.-r <= saturation_tol:
            return [0.]
        f = min(porosity_cap, porosity_scale*((1.-r)/(r-density_threshold))
                **(porosity_slope*r+porosity_intercept))
        trace = -3.*np.interp(time, t, p)
        equivalent = np.sqrt(f)*abs(trace)
        return [coefficient*np.exp(-activation_ratio)*rho*equivalent**(exponent-1.)*f*trace]

    plastic = np.zeros_like(t)
    for i in range(1, len(t)):
        plastic[i] = _integrate(rate, t[i-1:i+1], plastic[i-1:i],
                                rtol=1.e-10, atol=1.e-14)[0, -1]
    return plastic, np.minimum(1., initial_density*np.exp(-3.*plastic))


def monotone_memory_tension(
    *, times, strain_rate, stress_modes, branches, yield_stress, viscosity, exponent,
    rate_amplification, viscous_hardening, yield_hardening, saturation, stationary,
    memory_rate, memory_fraction, isotropic_rate, static_recovery, max_step=np.inf,
):
    """Monotone, constant positive strain-rate path with strain memory.

    Proportional loading only: memory radius = memory_fraction * accumulated
    plastic strain. Scalar branches (saturation stress, dynamic recovery,
    static recovery scale) have fourth-order static recovery. Isotropic
    static recovery is quadratic. Returns p, R and one row per branch.
    This restriction must not be extended to reversals by changing a sign.
    """
    t, total = _path(times, np.asarray(times)*strain_rate)
    coeff = np.asarray(stress_modes, dtype=float)
    params = (strain_rate, yield_stress, viscosity, exponent, rate_amplification,
              viscous_hardening, yield_hardening, saturation, stationary, memory_rate,
              memory_fraction, isotropic_rate, static_recovery)
    if (t[0] != 0 or not np.isfinite(params).all() or min(params) < 0.
            or min(strain_rate, viscosity, saturation) <= 0 or not max_step > 0.
            or exponent < 1 or memory_fraction > 1. or coeff.shape != (2,)
            or not np.isfinite(coeff).all() or coeff[0] <= 0
            or not np.isclose(coeff[0], -coeff[1], atol=0., rtol=1.e-8)):
        raise ValueError("Invalid virgin tensile ramp, stress modes or memory parameters.")
    data = np.asarray(branches, dtype=float)
    if (data.ndim != 2 or data.shape[1] != 3 or not len(data)
            or np.any(data <= 0) or not np.isfinite(data).all()):
        raise ValueError("Supply positive (saturation, recovery, static scale) triples.")
    limit, recovery, scale = data.T

    def rate(time, state):
        p, hardening = state[:2]
        x = state[2:]
        sigma = coeff[0]*strain_rate*time + coeff[1]*p
        v = max((sigma-x.sum()-yield_stress-yield_hardening*hardening)
                / (viscosity+viscous_hardening*hardening), 0.)
        # Bound extreme trial evaluations during the implicit ODE iteration.
        dp = v**exponent * np.exp(min(40., rate_amplification*v**(exponent+1)))
        q = -saturation*np.expm1(-2*memory_rate*memory_fraction*p)
        static = q - stationary*(1-(1-q/saturation)**2) - hardening
        dr = isotropic_rate*(q-hardening)*dp + static_recovery*abs(static)*static
        return np.r_[dp, dr, recovery*(limit-x)*dp - x*(np.abs(x)/scale)**3]

    history = _integrate(rate, t, np.zeros(2+len(data)), method="Radau",
                         max_step=max_step, rtol=2.e-10, atol=1.e-13)
    p = history[0]
    if np.any(np.diff(p) < -1.e-12) or np.any(p > total+1.e-12):
        raise RuntimeError("The solution is outside monotone tension.")
    return history
