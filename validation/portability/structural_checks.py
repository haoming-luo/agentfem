# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent uniaxial Q1 and finite-strain material controls. No stored answers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def oscillator(method, alpha, beta):
    """Unit square, nu=0. Symmetry reduces the FE equations to m=rho/3, k=E."""
    from agentfem import constitutive, fields, mesh, models, operators, studies
    from mpi4py import MPI

    domain = mesh.rectangle((0., 0.), (1., 1.), (1, 1), comm=MPI.COMM_SELF,
                            cell_type="quadrilateral")
    model = models.create(mesh=domain, study=studies.dynamic_solid(
        dimension=2, assumption="plane_stress", method=method))
    u = model.field(fields.displacement(domain))
    rho, young, dt = 13., 177., .04
    model.material(constitutive.isotropic_elastic(young=young, poisson=0., density=rho))
    model.clamp(u, on=mesh.face(domain, axis="x", value=0., tag=5))
    model.traction((2., 0.), on=mesh.face(domain, axis="x", value=1., tag=9))
    mass, stiffness = model.mass(u), model.stiffness(u)
    damping = operators.rayleigh_damping(mass, stiffness, mass_coefficient=alpha,
                                         stiffness_coefficient=beta)
    step = model.step(target=u, M=mass, C=damping, K=stiffness, dt=dt,
                      method=method, steps=5, progress=False)
    p = step.parameters
    m, k = rho / 3., young
    c = alpha * m + beta * k
    previous = np.zeros(3)
    peak = 0.
    for index in range(1, 6):
        step.run(until_step=index)
        state = step.state
        records = []
        for field in (state.u, state.v, state.a):
            array = field.value.x.array.reshape(-1, 2)
            x = field.value.function_space.tabulate_dof_coordinates()[:, 0]
            value = array[x.argmax(), 0]
            np.testing.assert_allclose(array[:, 0], value * x, atol=1.e-12)
            np.testing.assert_allclose(array[:, 1], 0., atol=1.e-12)
            records.append(value)
        old_u, old_v, old_a = previous
        disp, vel, acc = records
        np.testing.assert_allclose(
            [disp, vel], [old_u + dt * old_v + dt**2 * ((.5 - p.beta) * old_a + p.beta * acc),
                          old_v + dt * ((1. - p.gamma) * old_a + p.gamma * acc)],
            rtol=1.e-11, atol=1.e-14)
        balance = (m * (acc + p.alpha_m * (old_a - acc))
                   + c * (vel + p.alpha_f * (old_v - vel))
                   + k * (disp + p.alpha_f * (old_u - disp)))
        peak = max(peak, abs(balance - 2.))
        np.testing.assert_allclose(balance, 2., rtol=1.e-11)
        previous = records
    lifecycle = step.operator_lifecycle_summary()
    if lifecycle['matrix_assembly_count'] != 1 or lifecycle['solve_count'] != 5:
        raise ValueError('The fixed operator was not reused for five increments.')
    step.close()
    return peak


def uniaxial(root):
    """Compressible Neo-Hookean uniaxial extension, zero lateral traction."""
    import h5py
    from scipy.optimize import brentq

    result, = (Path(root) / 'nonlinear-results' / 'outputs').glob('*/result.json')
    data = json.loads(result.read_text(encoding='utf-8'))
    histories = {h['name']: h for h in data['history_records']}
    path = histories['loaded_end_reaction']
    extension = np.linspace(0., .1, 5)
    np.testing.assert_allclose(path['abscissa'], extension, atol=1.e-13)
    np.testing.assert_allclose(histories['load_factor']['values'], extension * 10., atol=1.e-13)
    E, nu = 1.e6, .3
    mu, lame = E / (2. * (1. + nu)), E * nu / ((1. + nu) * (1. - 2. * nu))
    forces = []
    with h5py.File(result.with_name('fields.h5')) as fields:
        frames = fields['Frames']
        if len(frames) != len(extension):
            raise ValueError('Missing accepted states.')
        for i, stretch in enumerate(1. + extension):
            lateral = brentq(lambda t, stretch=stretch: mu * (t*t - 1.) + lame * np.log(stretch*t*t),
                             .5, 1.5, xtol=1.e-15)
            nominal = mu * (stretch - lateral**2 / stretch)
            forces.append(nominal)
            frame = frames[f'{i:04d}']
            np.testing.assert_allclose(frame['Point/U'][:], frame['Geometry'][:] *
                                       [stretch - 1., lateral - 1., lateral - 1.], atol=2.e-10, rtol=1.e-8)
            stress = frame['Cell/S'][:].reshape(-1, 3, 3)
            expected = np.diag([nominal/lateral**2, 0., 0.])
            np.testing.assert_allclose(stress, np.broadcast_to(expected, stress.shape),
                                       rtol=1.e-8, atol=2.e-4)
    np.testing.assert_allclose(path['values'], forces, rtol=1.e-8, atol=1.e-6)
    return float(np.max(np.abs(np.subtract(forces, path['values']))))


if __name__ == '__main__':
    import sys
    for method in ('newmark', 'generalized_alpha'):
        for a, b in ((.7, .01), (.7, 0.), (0., .01)):
            print(method, a, b, 'peak residual [N]', oscillator(method, a, b))
    print('Neo-Hookean peak reaction difference [N]', uniaxial(sys.argv[1]))
