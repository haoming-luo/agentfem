# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""endoaxi2 independent, uniform uniaxial checks. No AgentFEM or Cast3M solver imports."""
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# mm, s, Celsius and MPa; all loading stays below the first hardening knot.
E, NU, YIELD = 74020., .3, 350.
TIMES = np.array([0., .14, .15, .2, .4, .7, 1., 1.3, 1.6, 1.9, 2.2, 2.5, 2.8,
                  3.1, 3.3, 3.5, 3.7, 3.9, 4.1])
PROBES = np.array([7, 9, 14, 18]) - 1
REFERENCE = np.array([[.03646, .02197, 368.9], [.05443, .03417, 376.0],
                      [.09296, .06337, 386.4], [.1143, .08131, 389.2]])
ARCHIVE = np.array([.1142986119365464, .0823297920430382, 388.1854055377803])


def coefficients(time):
    temp = 10 * time
    strain = time / 30 - 1.e-5 * temp**2
    peak = 581.1976 + (494.9783 - 581.1976) * temp / 100
    hardening = (peak - YIELD) / (.3 - peak / E)
    # Integral of the squared yield strength on [0, 0.25] / critical damage.
    calibration = .25 / .23 * (YIELD**2 + .25 * YIELD * hardening + (.25 * hardening)**2 / 3)
    return strain, hardening, calibration


def uniaxial(times):
    """Eliminate lateral strains by zero transverse stress; no tensor return or global solve."""
    p = r = damage = 0.
    trajectory = []
    for t in times:
        strain, h, calibration = coefficients(t)
        trial = E * (strain - p)
        strength = YIELD + h * r
        if trial > strength:
            dp = (trial - strength) / (E + (1 - damage) * h)
            r += (1 - damage) * dp
            p += dp
            damage += dp * (YIELD + h * r)**2 / calibration
        trajectory.append([p, damage, (1 - damage) * E * (strain - p), r])
    return np.array(trajectory)


def continuous_limit():
    """Integrate the differentiated uniaxial yield condition from first yield."""
    onset = brentq(lambda t: E * coefficients(t)[0] - YIELD, .14, .15)

    def evolution(t, state):
        r, damage = state
        _, h, calibration = coefficients(t)
        peak_rate = (494.9783 - 581.1976) / 10
        denom = .3 - (581.1976 + peak_rate * t) / E
        dh = peak_rate * (.3 - YIELD / E) / denom**2
        dp = (E * (1/30 - .002 * t) - dh * r) / (E + (1 - damage) * h)
        return [(1 - damage) * dp, dp * (YIELD + h * r)**2 / calibration]

    solution = solve_ivp(evolution, (onset, TIMES[-1]), [0., 0.], method="DOP853",
                         rtol=1.e-11, atol=1.e-14)
    if not solution.success:
        raise ArithmeticError(solution.message)
    return dict(first_yield_s=onset, D_end=solution.y[1, -1])


def coupled_point():
    """Axisymmetric two-invariant reduction of the public CENDOM iteration, not PASAPAS."""
    bulk = E / (3 * (1 - 2 * NU))
    shear = E / (2 * (1 + NU))
    p = r = damage = stress = previous = 0.

    def correction(lateral):
        # Stress difference q = axial - radial and hydrostatic mean m.
        q = stress + (1 - damage) * 2 * shear * (increment - lateral)
        m = stress / 3 + (1 - damage) * bulk * (increment + 2 * lateral)
        plastic, hard, d = p, r, damage

        def rate():
            triaxiality = 2 * (1 + NU) / 3 + 3 * (1 - 2 * NU) * (m / q)**2
            return (YIELD + h * hard)**2 * triaxiality / calibration

        for iteration in range(30):
            a = 1 - d
            strength = YIELD + h * hard
            excess = q / a - strength
            if (not iteration and excess <= 0) or abs(excess) < 1.e-8 * strength:
                return m - q / 3, plastic, hard, d, q
            slope = rate() / a
            dr = excess * a / (3 * shear + excess * slope + a * h)
            hard += dr
            q -= dr * (3 * shear + q * slope / a)
            m -= dr * m * slope / a
            # Smaller root of (D_new - D_old)(1 - D_new) = dr * rate_new.
            rhs = dr * rate()
            d += 2 * rhs / (a + sqrt(a * a - 4 * rhs))
            plastic += dr / (1 - d)
        raise ArithmeticError("material iteration did not converge")

    for t in TIMES[1:]:
        strain, h, calibration = coefficients(t)
        increment = strain - previous
        lateral = brentq(lambda x: correction(x)[0], -.55 * increment, -.28 * increment, xtol=1.e-16)
        residual, p, r, damage, stress = correction(lateral)
        if abs(residual) > 1.e-8:
            raise ArithmeticError("nonzero radial stress")
        previous = strain
    return np.array([p, damage, stress])


def sampled(n):
    return np.concatenate([np.linspace(a, b, n + 1)[1:] for a, b in zip(TIMES, TIMES[1:])])


def check(path, n):
    data = path.read_bytes()
    result = json.loads(data)
    if result["status"] != "completed" or result["trust_level"] != "verified":
        raise ValueError("require a complete, verified result")
    records = result["history_records"]
    fields = {f["name"]: f for f in records}
    if len(fields) != len(records):
        raise ValueError("duplicate history")
    time = sampled(n)

    def history(name, unit="1", shape=()):
        row = fields["gp." + name]
        if row["unit"] != unit or row["abscissa_unit"] != "s":
            raise ValueError("wrong units for " + name)
        np.testing.assert_allclose(row["abscissa"], time, atol=1.e-12, rtol=0)
        values = np.asarray(row["values"])
        if values.shape != (len(time), *shape) or not np.isfinite(values).all():
            raise ValueError("invalid history " + name)
        return values

    sigma = history("S", "kg/(m*s^2)", (3, 3)) * 1.e-6
    measured = np.column_stack((history("P"), history("D"), sigma[:, 2, 2], history("R")))
    predicted = uniaxial(time)
    probe_values = measured[n - 1::n, :3][PROBES]
    claims = result["verification"]["claims"]
    by_name = {entry["name"]: entry for entry in claims}
    if len(by_name) != 12 or len(claims) != 12:
        raise ValueError("expected 12 distinct deck checks")
    for i, (observed, expected) in enumerate(zip(probe_values, REFERENCE), 1):
        for j, name in enumerate(("p", "D", "s")):
            claim = by_name[f"{name}_{i}"]
            scale = 1.e6 if name == "s" else 1.
            target = expected[j] * scale
            if (claim["status"] != "passed" or claim["expected"] != target
                    or claim["absolute_tolerance"] != .05 * target or claim["relative_tolerance"] != 0.):
                raise ValueError(f"modified or failed check: {name}_{i}")
            np.testing.assert_allclose(claim["actual"], observed[j] * scale, rtol=1.e-14, atol=0.)
    worst_deck = np.max(abs(probe_values / REFERENCE - 1))
    if worst_deck > .05:
        raise ValueError("original deck error limit exceeded")
    # Absolute bounds for the independent replay only. No change to the deck's 12 limits.
    plastic = predicted[:, :1] * np.array([-.5, -.5, 1., 0., 0., 0.])
    errors = np.r_[np.max(abs(measured - predicted), axis=0),
                   np.max(abs(history("TEMP", "K") - 273.15 - 10*time)),
                   np.max(abs(history("E", shape=(3, 3))[:, 2, 2] - time / 30)),
                   np.max(abs(sigma[:, :2, :])),
                   np.max(abs(history("PLASTIC", shape=(6,)) - plastic))]
    if np.any(errors > [1.e-9, 1.e-9, 1.e-5, 1.e-9, 1.e-9, 1.e-11, 1.e-5, 1.e-9]):
        raise ValueError(f"uniaxial replay failed: {errors}")
    return dict(result_sha256=hashlib.sha256(data).hexdigest(),
                final=measured[-1, :3].tolist(),
                max_abs_error=errors.tolist(), worst_deck_percent=100*worst_deck,
                D_gap_vs_archive_percent=100*(measured[-1, 1] / ARCHIVE[1] - 1))


def report(paths):
    station_damage = {n: uniaxial(sampled(n))[n-1::n, 1] for n in (1, 4, 8, 64, 256)}
    coupled = coupled_point()
    return dict(
        final_columns=["P", "D", "Szz_MPa"],
        error_columns=["P", "D", "Szz_MPa", "R", "T_K", "Ezz", "transverse_MPa", "plastic_tensor"],
        finite_element={str(n * 18): check(p, n) for p, n in zip(paths, (1, 4, 8), strict=True)},
        point_D_end={str(n * 18): seq[-1] for n, seq in station_damage.items()},
        rate_limit=continuous_limit(),
        first_common_D_difference_s=TIMES[1:][np.flatnonzero(abs(station_damage[1] - station_damage[4]) > 1.e-11)[0]],
        coupled_18_zero_radial_stress=coupled.tolist(),
        archive_18=ARCHIVE.tolist(),
        coupled_minus_archive_percent=(100 * (coupled / ARCHIVE - 1)).tolist()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs=3, type=Path, help="result.json files for 18, 72 and 144 steps, in order")
    print(json.dumps(report(parser.parse_args().results), indent=2, allow_nan=False))
