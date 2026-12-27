# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Synthetic finite-strain AD control. No artifact loading or public provider."""

import argparse
import json
from pathlib import Path

import numpy as np


def _rotation(rng, n):
    q, _ = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    q[:, :, 0] *= np.sign(np.linalg.det(q))[:, None]
    return q


def _inputs(rng, n):
    stretches = np.exp(rng.uniform(-.22, .22, (n, 3)))
    return (_rotation(rng, n)*stretches[:, None, :]) @ _rotation(rng, n)


def _reference(f, law, *, excess=0.):
    """Installed Mooney-Rivlin point controls plus optional quadratic stiffening."""
    from agentfem.constitutive import hyperelasticity as physical

    energy = np.array([physical.mooney_rivlin_energy_value(row, law) for row in f])
    stress = np.stack([physical.mooney_rivlin_first_piola_value(row, law) for row in f])
    if excess:
        inv_t = np.linalg.inv(f).transpose(0, 2, 1)
        scale = np.linalg.det(f)**(-2./3.)
        trace = np.sum(f*f, axis=(1, 2))
        x = scale*trace - 3.
        dx = 2.*scale[:, None, None]*(f - (trace/3.)[:, None, None]*inv_t)
        energy += excess*x*x
        stress += (2.*excess*x)[:, None, None]*dx
    return energy, stress


def _independent_energy(f, law, correction):
    """Direct invariants from C and trace(C²), independent of the AD polynomial."""
    c = f.transpose(0, 2, 1) @ f
    j = np.linalg.det(f)
    i1 = np.trace(c, axis1=1, axis2=2)
    i2 = .5*(i1*i1 - np.trace(c@c, axis1=1, axis2=2))
    x = np.column_stack((j**(-2./3.)*i1-3., j**(-4./3.)*i2-3., (j-1.)**2))
    return x @ [law.c10, law.c01, .5*law.bulk_modulus] + law.mu * correction(x)


def _mlp(t, law, upload):
    """Declare a 3→5→4→1 layout. Supply independent live tensors by name."""
    from agentfem.learning._device_energy import PointwiseMLPEnergy

    def linear(n, m):
        return t.nn.Linear(n, m, device="meta", dtype=t.float64)

    model = t.nn.Sequential(linear(3, 5), t.nn.Tanh(), linear(5, 4), t.nn.Tanh(), linear(4, 1))
    rng = np.random.default_rng(34)
    raw = {name: rng.uniform(-.45, .45, value.shape) for name, value in model.named_parameters()}
    state = {name: upload(value).requires_grad_() for name, value in raw.items()}

    def correction(x):
        y = np.tanh(x @ raw["0.weight"].T + raw["0.bias"])
        y = np.tanh(y @ raw["2.weight"].T + raw["2.bias"])
        g = (y @ raw["4.weight"].T + raw["4.bias"])[:, 0]
        return (x*x).sum(axis=1) * g*g

    return PointwiseMLPEnergy(law, model, state), correction


def _fit(t, law, upload, rng):
    """Fit synthetic first-invariant stiffening using energy and PK1 labels."""
    from agentfem.learning._device_energy import DeviceEnergy

    f = _inputs(rng, 192)
    energy, pk1 = _reference(f, law, excess=.12*law.mu)
    f, energy, pk1 = map(upload, (f, energy, pk1))
    weights = upload(rng.uniform(.16, .42, (6, 4))).requires_grad_()
    network = DeviceEnergy(law, weights)
    optimizer = t.optim.Adam([weights], lr=.045, capturable=weights.is_cuda, foreach=False)

    def loss(rows):
        response = network.evaluate(f[rows])
        error = ((response.energy-energy[rows]).square().mean()
                 + (response.first_piola-pk1[rows]).square().mean())
        return error, response.ok & t.isfinite(error)

    train, held = slice(None, 128), slice(128, None)
    start, ok = loss(held)
    start = start.detach()
    for _ in range(100):
        optimizer.zero_grad(set_to_none=True)
        objective, valid = loss(train)
        objective.backward()
        ok = ok & valid & t.isfinite(weights.grad).all()
        optimizer.step()
    end, valid = loss(held)
    if not bool(ok & valid & (end < .05*start)):
        raise ArithmeticError("Synthetic energy fit failed its held-out reduction check.")
    return dict(train=128, held_out=64, steps=100, initial_loss=float(start),
                final_loss=float(end.detach()), ratio=float((end/start).detach()))


def _assembly(t, network, upload):
    """Connect two Tet4s to live tensors and compare the two derivative routes."""
    from agentfem.elements._local_assembly import NodalSum
    from agentfem.elements._resident_elements import bind_elements

    xyz = np.vstack((np.zeros(3), np.eye(3), np.ones(3)))
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    plan = bind_elements(xyz, cells, 1., t, upload)
    kinematics = plan.kinematics("finite_strain", xyz, upload)
    scatter = NodalSum(t, upload, plan.incidence, len(xyz))
    rng = np.random.default_rng(117)
    displacement = upload(.05*rng.normal(size=xyz.shape)).requires_grad_()
    vector = upload(rng.normal(size=xyz.shape))
    f, ok = kinematics(displacement)
    response = network.evaluate(f, plan.displacement_gradient(vector))
    potential = (plan.volume[:, 0, 0] * response.energy).sum()
    nodal, = t.autograd.grad(potential, displacement, create_graph=True)
    action, = t.autograd.grad(nodal, displacement, vector, retain_graph=True)
    residual = scatter(plan.force(response.first_piola))
    assembled = scatter(plan.force(response.tangent_action))
    derivatives = t.autograd.grad(residual.square().sum(), network.weights)
    sensitivity = t.stack([d.abs().max() for d in derivatives])
    # This is the only acceptance observation. Kinematics, constitutive
    # evaluation, assembly and differentiation above share the same graph.
    if not bool(ok & response.ok & t.isfinite(sensitivity).all() & (sensitivity.abs().max() > 0.)):
        raise ArithmeticError("Rejected shared-node derivative control.")
    return dict(element_gradient=float((nodal-residual).detach().abs().max()),
                element_action=float((action-assembled).detach().abs().max()),
                weight_sensitivity=float(sensitivity.abs().max()))


def _controls(t, law, raw, batch, upload, network, correction):
    def magnitude(value):
        return float(value.detach().abs().max())

    f, h, k, q = batch
    base = network.evaluate(f, h).checked()
    rotated = network.evaluate(q@f, q@h).checked()
    if base.energy.device != f.device or base.first_piola.dtype != t.float64:
        raise AssertionError("Wrong execution device or precision.")
    errors = dict(energy=magnitude(base.energy-upload(_independent_energy(raw, law, correction))),
                  objectivity_energy=magnitude(base.energy-rotated.energy),
                  objectivity_pk1=magnitude(q@base.first_piola-rotated.first_piola),
                  objectivity_action=magnitude(q@base.tangent_action-rotated.tangent_action))
    other = network.evaluate(f, k).checked()
    errors["major_symmetry"] = magnitude((base.tangent_action*k-other.tangent_action*h).sum((1, 2)))
    step = 2.e-6
    fd = (network.evaluate(f+step*h).checked().first_piola
          - network.evaluate(f-step*h).checked().first_piola) / (2.*step)
    errors["fd_action"] = magnitude(fd-base.tangent_action)
    delta = h.detach().cpu().numpy() * step
    slope = (_independent_energy(raw+delta, law, correction)
             - _independent_energy(raw-delta, law, correction)) / (2.*step)
    errors["fd_energy"] = magnitude((base.first_piola*h).sum((1, 2))-upload(slope))
    element = _assembly(t, network, upload)
    sensitivity = element.pop("weight_sensitivity")
    errors.update(element)
    invalid = np.repeat(np.eye(3)[None], 4, axis=0)
    invalid[:, 0, 0] = [-1., 0., np.nan, 2.01]
    if bool(network.evaluate(upload(invalid)).valid.any()):
        raise AssertionError("Invalid finite-strain input was accepted.")
    return dict(max_abs=errors, weight_sensitivity=sensitivity)


def qualify(device="cpu"):
    """Run the same tests on CPU or explicitly requested CUDA, never fall back."""
    from agentfem.dependencies import cuda_torch, require
    from agentfem.learning._device_energy import DeviceEnergy

    if device not in ("cpu", "cuda"):
        raise ValueError("Choose cpu or cuda.")
    t = (cuda_torch("finite-strain energy research") if device == "cuda" else
         require("torch", extra="ml", capability="Finite-strain energy research"))
    from agentfem.constitutive.hyperelasticity import mooney_rivlin

    def upload(a):
        return t.tensor(a, device=device)

    rng = np.random.default_rng(516)
    law = mooney_rivlin(shear_modulus=12., first_invariant_fraction=.62, bulk_modulus=40.)
    raw = _inputs(rng, 64)
    f, h, k, q = map(upload, (raw, rng.normal(size=raw.shape),
                              rng.normal(size=raw.shape), _rotation(rng, len(raw))))
    batch = f, h / h.square().sum(dim=(1, 2), keepdim=True).sqrt(), k, q
    raw_weights = rng.uniform(-.9, .9, (7, 4))
    network = DeviceEnergy(law, upload(raw_weights).requires_grad_())
    w = np.tanh(raw_weights)**2

    def correction(x):
        return np.log(np.cosh(x @ w[:, :3].T)) @ w[:, 3]

    result = _controls(t, law, raw, batch, upload, network, correction)
    physical = DeviceEnergy(law, upload(np.zeros((1, 4)))).evaluate(f, differentiable=False).checked()
    reference, stress = map(upload, _reference(raw, law))
    result["max_abs"].update(physical_energy=float((physical.energy-reference).abs().max()),
                             physical_pk1=float((physical.first_piola-stress).abs().max()))
    mlp = _controls(t, law, raw, batch, upload, *_mlp(t, law, upload))
    for name, report in (("log-cosh", result), ("mlp", mlp)):
        for label, value in report["max_abs"].items():
            tolerance = 3.e-7 if label.startswith("fd_") else 2.e-11
            if not np.isfinite(value) or value > tolerance:
                raise AssertionError(f"Device energy {name} control {label} exceeded {tolerance:.2g}.")
    return dict(device=device, precision="float64", torch=str(t.__version__), points=len(raw),
                **result, mlp=mlp, fit=_fit(t, law, upload, rng), cuda_verified=device == "cuda")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(qualify(args.device), sort_keys=True, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result + "\n")
    print(result)
