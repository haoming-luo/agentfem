# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Synthetic energy network for device qualification. No trained artifact or material fit."""

import numpy as np
from agentfem import constitutive as c


class EnergyNetwork:
    """psi(e) = sum log cosh(W e), with engineering shear in e."""

    name = "energy_network_probe"
    state_schema = c.MaterialStateSchema("stateless")
    parameter_schema = c.MaterialParameterSchema("fixed_weights")
    tangent_convention = c.small_strain_tangent_convention(shear_convention="engineering")

    def __init__(self, weights, device):
        import torch
        self.weights = torch.as_tensor(weights, device=device)
        self.products = (self.weights[:, :, None] * self.weights[:, None, :]).reshape(-1, 36)
        self.device = device

    def evaluate(self, strains):
        import torch
        w = self.weights
        features = strains[:, [0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]]
        features[:, 3:] *= 2.
        e = torch.as_tensor(np.ascontiguousarray(features), device=self.device, dtype=w.dtype)
        activation = (e @ w.T).tanh()
        stress = activation @ w
        tangent = (1 - activation.square()) @ self.products
        assert stress.device.type == tangent.device.type == self.device
        full = stress.cpu().numpy()[:, [0, 3, 5, 3, 1, 4, 5, 4, 2]]
        return full.reshape(-1, 3, 3), tangent.cpu().numpy().reshape(-1, 6, 6)

    def update(self, point):
        stress, tangent = self.evaluate(point.strain_new[None])
        return c.SmallStrainMaterialPointOutput(
            cauchy_stress=stress[0], consistent_tangent=tangent[0], state_new=point.state_old,
            state_schema=self.state_schema, tangent_convention=self.tangent_convention)

    def update_batch(self, request):
        stress, tangent = self.evaluate(request.strain_new)
        return c.SmallStrainMaterialPointBatchOutput(
            cauchy_stress=stress, consistent_tangent=tangent, state_new=request.state_old,
            state_schema=self.state_schema, tangent_convention=self.tangent_convention)


def benchmark(device, count, repeats, compare):
    rng = np.random.default_rng(75)
    raw = rng.normal(size=(count, 3, 3))
    strain = .001 * (raw + raw.swapaxes(1, 2))
    weights = rng.normal(scale=50., size=(256, 6)).astype(
        np.float32 if device == "mps" else np.float64)
    request = c.SmallStrainMaterialPointBatchInput(
        strain_old=np.zeros_like(strain), strain_new=strain, time=1., time_increment=1.,
        parameters={}, state_old=np.empty((count, 0)), state_schema=EnergyNetwork.state_schema,
        parameter_schema=EnergyNetwork.parameter_schema)
    providers = {d: EnergyNetwork(weights, d) for d in ("cpu", device)}

    def evaluate(target):
        response = c.validated_small_strain_batch_update(providers[target], request)
        return response.cauchy_stress, response.consistent_tangent

    # Independent directional differentiation, including all three shear components.
    w = weights.astype(float)
    e = strain[0][[0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]] * [1, 1, 1, 2, 2, 2]
    def stress(v):
        return np.tanh(w @ v) @ w
    jac = np.column_stack([(stress(e + d) - stress(e - d)) / 2.e-8 for d in 1.e-8 * np.eye(6)])

    def check(y, control):
        tol = 1.e-5 if device == "mps" else 1.e-10
        for a, b in zip(y, control, strict=True):
            assert np.max(np.abs(a - b)) <= tol * np.max(np.abs(b))
        np.testing.assert_allclose(y[1][0], jac, rtol=2.e-5, atol=.5 if device == "mps" else 1.e-4)

    tasks = {d: (lambda d=d: evaluate(d)) for d in providers}
    return dict(points=count, precision=str(weights.dtype), timing=compare(tasks, repeats, check))
