# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""FP64 wave impact. Developer qualification of coupled operators, not a new Step.

Each rod has unit-area, unit-length two-node cells, unit density and
zero transverse strain. A cohesive spring at the left end softens as the
right end strikes a fixed plane, compresses plastically and releases. Opposite end forces are assembled in a fixed order. No friction,
remeshing, general surface search or customer material is timed here.
"""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from agentfem._cohesive_arrays import opening_trial
from agentfem.boundary_models.contact_response import _normal_response
from agentfem.constitutive import _j2_batch as j2
from agentfem.constitutive.plasticity import J2LinearIsotropicHardening
from agentfem.time import _explicit_arrays as central


LAW = J2LinearIsotropicHardening(100., .25, .15, hardening_modulus=5.)
DT, CELLS, STEPS, PENALTY = .01, 8, 224, 250.
PEAK, FAILURE, STIFFNESS = .009, .05, 1.


def _initial(count):
    # Lumped mass 1 at interiors, 1/2 at the two ends.
    mass = np.ones(CELLS + 1)
    mass[[0, -1]] = .5
    speed = np.linspace(.033, .057, count)
    gap = np.linspace(.002, .005, count)
    return np.broadcast_to(speed[:, None], (count, CELLS + 1)).copy(), gap, mass


def _advance(count, *, torch=None, device="cpu", scalar=False):
    """Only a completed trajectory is exported. No host sync in the tensor loop."""
    v, gap, mass = _initial(count)
    inverse = 1. / mass
    basis = j2._basis(True)
    if torch is not None:
        def tensor(a):
            return torch.as_tensor(a, device=device)
        v, gap, inverse = map(tensor, (v, gap, inverse))
        basis = tuple(map(tensor, basis))
        xp = torch
        options = dict(device=device, dtype=torch.float64)
    else:
        xp, options = np, {}

    u, a = xp.zeros_like(v), xp.zeros_like(v)
    residual = xp.empty_like(v)
    strain = xp.zeros((count * CELLS, 3, 3), **options)
    pe = xp.zeros_like(strain)
    p = xp.zeros((len(pe),), **options)
    maximum = xp.zeros_like(gap)
    pressure = xp.empty((STEPS, count), **options)
    energy = xp.empty_like(pressure)
    bond, damage = xp.empty_like(pressure), xp.empty_like(pressure)
    if scalar:
        states = [None] * len(pe)
    else:
        trial, mid = xp.empty_like(u), xp.empty_like(v)
    for i in range(STEPS):
        if scalar:
            # Independent displacement-Verlet predictor and velocity corrector.
            u = u + DT * (v + (.5 * DT) * a)
        else:
            central.predict_into(xp, trial, u, v, a, DT, scratch=mid)
            u, trial = trial, u
            central.half_step_into(xp, mid, v, a, DT)
        strain[:, 0, 0] = (u[:, 1:] - u[:, :-1]).reshape(-1)
        if scalar:
            updates = [LAW.update(e, old) for e, old in zip(strain, states, strict=True)]
            states = [r.state for r in updates]
            stress = np.stack([r.stress for r in updates])
            pe = np.stack([s.plastic_strain for s in states])
            p = np.asarray([s.equivalent_plastic_strain for s in states])
            # Independent gap and action sign for the reference.
            penetration = np.maximum(u[:, -1] - gap, 0.)
            pressure[i] = PENALTY * penetration
            energy[i] = PENALTY * penetration**2 / 2
            # Independent envelope with linear softening and secant unloading.
            maximum = np.maximum(maximum, u[:, 0])
            envelope = STIFFNESS * PEAK * np.maximum(FAILURE - maximum, 0.) / (FAILURE - PEAK)
            secant = np.where(maximum <= PEAK, STIFFNESS, envelope / np.maximum(maximum, PEAK))
            damage[i] = 1. - secant / STIFFNESS
            bond[i] = np.where(u[:, 0] < 0., STIFFNESS, secant) * u[:, 0]
        else:
            stress, _, pe, p, _ = j2._radial_return(
                xp, basis, LAW, strain, pe, p, stress_only=True,
            )
            maximum, damage[i], _, bond[i] = opening_trial(
                xp, u[:, 0], maximum, PEAK, FAILURE, STIFFNESS, STIFFNESS,
            )
            _, pressure[i], energy[i] = _normal_response(gap - u[:, -1], PENALTY)
        s = stress[:, 0, 0].reshape(count, CELLS)
        residual[:, 0] = bond[i] - s[:, 0]
        residual[:, 1:-1] = s[:, :-1] - s[:, 1:]
        residual[:, -1] = s[:, -1] + pressure[i]
        if scalar:
            updated = -residual / mass
            v += .5 * DT * (a + updated)
            a = updated
        else:
            central.acceleration_into(xp, a, residual, inverse)
            central.half_step_into(xp, v, mid, a, DT)

    result = dict(u=u, v=v, a=a, stress=stress, plastic=pe, peeq=p,
                  pressure=pressure, contact_energy=energy, bond=bond,
                  damage=damage, maximum_opening=maximum)
    if torch is not None:
        for key, value in result.items():
            if value.device.type != device or value.dtype != torch.float64:
                raise RuntimeError("Unexpected device or arithmetic in impact trajectory.")
            result[key] = value.cpu().numpy()
    return result


def _check(actual, reference):
    errors = {}
    for key, expected in reference.items():
        value = actual[key]
        if not np.isfinite(value).all():
            raise FloatingPointError(key)
        np.testing.assert_allclose(value, expected, rtol=2e-10, atol=2e-12, equal_nan=False)
        errors[key] = float(np.max(np.abs(value - expected)))
    pressure = actual["pressure"]
    hit = pressure > 0
    if hit[0].any() or not hit.any(axis=0).all() or hit[-1].any() or actual["peeq"].max() <= 0:
        raise AssertionError("Expected free flight, impact, plasticity and release.")
    np.testing.assert_array_equal(hit, reference["pressure"] > 0)
    v0, _, mass = _initial(pressure.shape[1])
    damage = actual["damage"]
    if (damage[0].any() or np.min(damage) < 0. or np.max(damage) > 1.
            or np.min(np.diff(damage, axis=0)) < -1.e-14
            or not ((damage > 0.) & (damage < 1.)).any()
            or not (actual["maximum_opening"] > actual["u"][:, 0]).any()):
        raise AssertionError("Expected irreversible cohesive softening and unloading.")
    # Zero initial force. At the last half-step the spring may still exert force.
    bond = actual["bond"]
    impulse = pressure.sum(axis=0) + bond.sum(axis=0) - .5 * bond[-1]
    imbalance = (actual["v"] - v0) @ mass + DT * impulse
    np.testing.assert_allclose(imbalance, 0., atol=2.e-12)
    errors["impulse_balance"] = float(np.max(np.abs(imbalance)))
    return errors


def qualify(count, repeats, device):
    if not 1 <= count <= 65536 or repeats < 1 or device not in ("cpu", "cuda", "torch-cpu"):
        raise ValueError("Select 1..65536 rods, positive repeats and an explicit target.")
    kw = {}
    if device == "cuda":
        kw = dict(torch=j2._cuda(), device="cuda")
    elif device == "torch-cpu":
        import torch
        kw = dict(torch=torch)
    control = _advance(3, scalar=True)
    oracle = _check(_advance(3, **kw), control)
    reference = _advance(count)
    errors = _check(_advance(count, **kw), reference)

    def measure(options):
        start = perf_counter()
        result = _advance(count, **options)
        elapsed = 1000 * (perf_counter() - start)
        _check(result, reference)
        return elapsed

    cpu, target = [], []
    for i in range(repeats):
        order = [(cpu, {}), (target, kw)]
        for row, options in (order[::-1] if i % 2 else order):
            row.append(measure(options))
    result = dict(device=device, rods=count, cells=count * CELLS, dt=DT, steps=STEPS,
                  scalar_max_abs=oracle, numpy_max_abs=errors, peak_pressure=float(reference["pressure"].max()),
                  peak_damage=float(reference["damage"].max()),
                  peak_peeq=float(reference["peeq"].max()), numpy_ms=cpu, target_ms=target,
                  timing="full trajectories incl. setup, transfers and final readback, excluding checks",
                  nvidia_verified=device == "cuda")
    if kw:
        result.update(torch=str(kw["torch"].__version__), speedup=median(cpu) / median(target))
    if device == "cuda":
        result.update(gpu=kw["torch"].cuda.get_device_name(), cuda=kw["torch"].version.cuda)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "torch-cpu"), required=True)
    parser.add_argument("--rods", type=int, default=1025)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = qualify(args.rods, args.repeats, args.device)
    payload = json.dumps(data, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
