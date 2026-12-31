# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent material, equilibrium, stability and dynamic controls."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def oscillator(method, alpha, beta, *, solver_options=None):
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
                      method=method, steps=5, progress=False, solver_options=solver_options)
    p = step.parameters
    m, k = rho / 3., young
    c = alpha * m + beta * k
    # The traction is present from t=0. With u0 = v0 = 0, m a0 = 2 N.
    previous = (0., 0., 2. / m)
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

    result, = (Path(root) / 'nonlinear-results' / 'outputs').glob('**/result.json')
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
            lateral = brentq(lambda t, axial=stretch: mu * (t*t - 1.) + lame * np.log(axial*t*t),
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


def check_material_cycle(root):
    """Verify the prescribed path and the accepted time in every material cell."""
    import runpy

    fields = runpy.run_path(str(Path(__file__).with_name("compare_installed.py")))["fields"]
    path, = (Path(root) / "history_material").glob("outputs/**/results.xdmf")
    data = dict(fields(path))
    times = np.arange(1, 17) / 8.
    prescribed = np.interp(times, [0., .5, 1., 1.5, 2.], [0., .12, .12, -.024, 0.])
    if sum(k.endswith("/time") for k in data) != len(times):
        raise ValueError("Expected 16 accepted material frames")
    for i, (t, displacement) in enumerate(zip(times, prescribed)):
        prefix = f"{path.name}/{i}/"
        np.testing.assert_allclose(data[prefix + "time"], t, rtol=0., atol=1.e-13)
        np.testing.assert_allclose(data[prefix + "Cell/AGE_CELL"], t, rtol=0., atol=1.e-12)
        right = np.isclose(data[prefix + "points"][:, 0], 1., rtol=0., atol=1.e-12)
        if not right.any():
            raise ValueError("Missing loaded edge")
        np.testing.assert_allclose(data[prefix + "Node/Displacement"][right, 0],
                                   displacement, rtol=0., atol=1.e-12)
    if not np.max(np.abs(data[prefix + "Cell/Q_CELL"])) > 0.:
        raise ValueError("Lost material history at unload")


def check_projects(root):
    """Read sealed results only. No imports of returned project code."""
    def results(name):
        path, = (Path(root) / name).glob('outputs/**/result.json')
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["status"] != "completed":
            raise ValueError(f"{name} did not complete")
        return ({r["name"]: np.asarray(r["value"]) for r in data["quantity_records"]},
                {r["name"]: (np.asarray(r["abscissa"]), np.asarray(r["values"]))
                 for r in data["history_records"]})

    q, _ = results("linear_buckling_column")
    factors = q["load_factors"]
    if (factors.shape != (3,) or not np.isfinite(factors).all() or not np.all(np.diff(factors) > 0)
            or q["relative_residuals"].shape != factors.shape
            or not np.all(np.abs(q["relative_residuals"]) < 1.e-8)):
        raise ValueError("Invalid critical factors or eigenpair residuals")
    # Clamped-free and clamped-guided columns have different effective lengths.
    euler = np.pi**2 * 1000. / (48. * 20.**2)
    np.testing.assert_allclose(factors[0], euler, rtol=.01)
    q, history = results("imperfect_column")
    np.testing.assert_allclose(q["ideal_critical_stress"], 4 * euler, rtol=.01)
    shortening, force = history["compression_force"]
    np.testing.assert_allclose(shortening[-1], .05, atol=1.e-13, rtol=0)
    if not np.all(np.diff(shortening) > 0) or not force[-1] > 0:
        raise ValueError("Invalid compression path")

    q, history = results("shallow_arch_arc_length")
    crown, load = history["load_displacement"]
    if (len(load) != 80 or not np.all(np.isfinite(load)) or not np.all(np.diff(crown) > 0)
            or not np.any(np.diff(load) < 0)):
        raise ValueError("Arc length did not trace the descending branch")
    for key in ("equilibrium_residuals", "arc_constraint_errors"):
        if q[key].shape != load.shape or not np.all(np.abs(q[key]) < 1.e-8):
            raise ValueError(f"Failed continuation check: {key}")

    _, pulse = results("explicit_nodal_pulse")
    time, applied = pulse["external_force_2"]
    np.testing.assert_allclose(time[[0, -1]], [0., 50.e-6], atol=1.e-15, rtol=0.)
    expected = np.where(time <= 25.e-6, -1230. * np.sin(np.pi * time / 25.e-6), 0.)
    np.testing.assert_allclose(applied, expected, rtol=1.e-10, atol=1.e-8)
    work = pulse["external_work"][1]
    defect = pulse["total_mechanical_energy"][1] - work
    if not np.all(np.diff(time) > 0) or not work[-1] > 0 or not np.max(abs(defect)) < 1.e-5 * work[-1]:
        raise ValueError("Invalid time or excessive energy drift in the pulse")

    _, tet = results("composite_tet_dynamics")
    accepted = tet["accepted_increment"][1]
    np.testing.assert_array_equal(accepted, np.arange(1, 6))
    error = tet["external_work"][1] - tet["total_accounted_energy"][1]
    np.testing.assert_allclose(tet["energy_balance_error"][1], error, atol=1.e-14)
    if not tet["station.U1"][1][-1] > 0.:
        raise ValueError("No positive response to the end traction")
    check_material_cycle(root)
    q, _ = results("reentrant_honeycomb")
    # Clapeyron's theorem for monotonic linear extension of the 3x3 array.
    work = .5 * (3. * np.sqrt(3.) * .001) * q["right_reaction"]
    np.testing.assert_allclose(q["strain_energy"], work, rtol=1.e-8, atol=1.e-14)
    print("Euler factors, nonlinear paths, pulse, composite energy ledger and material cycle verified")


if __name__ == '__main__':
    import sys
    if sys.argv[1:2] == ["--projects"]:
        check_projects(sys.argv[2])
        sys.exit(0)
    for method in ('newmark', 'generalized_alpha'):
        for a, b in ((.7, .01), (.7, 0.), (0., .01)):
            print(method, a, b, 'peak residual [N]', oscillator(method, a, b))
    print('Neo-Hookean peak reaction difference [N]', uniaxial(sys.argv[1]))
