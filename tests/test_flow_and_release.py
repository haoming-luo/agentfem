# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent reduced mechanics, modal and accepted-state controls."""

import numpy as np
import pytest
import ufl
from basix.ufl import element
from dolfinx import mesh as dmesh
from mpi4py import MPI

from agentfem import constraints, dynamics, fields, mesh, models, operators, problems, studies, time


def _rod(L):
    x = np.linspace(0.0, 1.0, 13) ** 1.25 * L
    line = mesh.from_arrays(
        coordinates=x[:, None] * np.array([0.0, 1.0, 0.0]),
        cells=np.column_stack((np.arange(12, 0, -1), np.arange(11, -1, -1))),
        coordinate_element=ufl.Mesh(element("Lagrange", "interval", 1, shape=(3,))),
        comm=MPI.COMM_SELF,
    )
    model = models.create(study=studies.modal_solid(dimension=3), mesh=line)
    q = model.field(fields.vector_unknown(line, dim=6))
    axes = np.roll(np.eye(3), -1, axis=0)
    K = operators.euler_bernoulli_beam_operator(
        q.trial, q.test, rigidities=(100.0, 30.0, 6.0, 8.0), frame=axes
    )
    M = operators.euler_bernoulli_mass_operator(
        q.trial, q.test, line_density=1.25, polar_inertia=0.4, frame=axes
    )
    model.fix(q, location=lambda X: X[1] >= -1.0e-10, components=(1, 2, 3, 4))
    model.fix(q, location=lambda X: np.isclose(X[1], 0.0) | np.isclose(X[1], L), components=(0,))
    return model.step(target=q, K=K, M=M, modes=3)


@pytest.mark.parametrize("length,added", [(3.0, 0.5), (1.7, 0.2)])
def test_nonuniform_rotated_beam_diverges_at_euler_load(length, added):
    # Static divergence occurs at added_mass * V² = Euler compression.
    threshold = np.pi / length * np.sqrt(6.0 / added)
    grid = threshold * np.array([0.0, 0.97, 1.03])
    response = dynamics.axial_flow_spectrum(_rod(length), speeds=grid, added_mass=added)
    np.testing.assert_array_equal(response.divergence_bracket(), grid[1:])
    expected = (np.pi / length) ** 2 * np.sqrt(6 / 1.25) / (2 * np.pi)
    assert response.frequencies[0, 3].real == pytest.approx(expected, rel=1.0e-4)
    assert np.any(response.frequencies[2].imag < 0)
    assert not np.allclose(response.frequencies[1], response.frequencies[0])


def test_flow_rejects_missing_bracket_and_invalid_added_inertia():
    step = _rod(2.0)
    with pytest.raises(ValueError, match="added mass"):
        dynamics.axial_flow_spectrum(step, speeds=[0.0, 1.0], added_mass=2.0)
    with pytest.raises(ValueError, match="bracketed"):
        dynamics.axial_flow_spectrum(step, speeds=[0.0, 0.1], added_mass=0.1).divergence_bracket()


def _wet(rho, support, *, harmonic=1, thickness=0.006):
    annulus = mesh.rectangle(
        (0.203, 0.0), (0.597, 1.0), (2, 3), cell_type="quadrilateral", comm=MPI.COMM_SELF
    )
    p = fields.scalar_unknown(annulus)
    return dynamics.cylindrical_shell_modes(
        p,
        inner=dynamics.CylindricalShell(0.2, thickness, 1.3e11, 0.2),
        outer=dynamics.CylindricalShell(0.6, 0.006, 1.2e11, 0.3),
        density=rho,
        sound_speed=1500.0,
        harmonic=harmonic,
        ground_stiffness=(support, support),
        link_stiffness=1.0e6,
        modes=2,
    )


def test_fourier_shell_grid_density_stiffness_and_invalid_boundaries():
    wet = _wet(750.0, 2.0e6)
    assert np.max(wet.residuals) < 1.0e-8
    # Higher water density adds inertia while the shell stiffness stays fixed.
    assert np.all(wet.pressure.frequencies > _wet(1200.0, 2.0e6).pressure.frequencies)
    assert np.all(wet.pressure.frequencies < _wet(750.0, 4.0e6).pressure.frequencies)
    assert _wet(750.0, 2.0e6, harmonic=2).pressure.frequencies[0] > wet.pressure.frequencies[0]
    with pytest.raises(ValueError, match="translation"):
        _wet(750.0, 0.0)
    with pytest.raises(ValueError, match="wetted face"):
        _wet(750.0, 1.0e6, thickness=0.008)


def test_pressure_condensation_recovers_block_equilibrium():
    K = np.array([[4.0, -1.0], [-1.0, 3.0]])
    C = np.array([[1.0, 2.0], [0.0, 1.0], [1.0, 0.0]])
    M = np.eye(3)
    effective, recovery = dynamics.condense_massless_structure(K, C, M)
    p = np.array([1.0, 2.0, -3.0])
    np.testing.assert_allclose(K @ (recovery @ p), C.T @ p)
    np.testing.assert_allclose(effective @ p, p + C @ (recovery @ p))
    with pytest.raises(ValueError, match="positive definite"):
        dynamics.condense_massless_structure(np.zeros((2, 2)), C, M)
    with pytest.raises(ValueError, match="symmetric"):
        dynamics.condense_massless_structure(K + np.array([[0.0, 0.01], [0.0, 0.0]]), C, M)
    with pytest.raises(ValueError, match="fluid mass"):
        dynamics.condense_massless_structure([[1.0]], [[2.0]], [[-1.0]])
    np.testing.assert_allclose(dynamics.condense_massless_structure([[1.0]], [[2.0]], [[0.0]])[0], [[4.0]])


def test_cubic_radial_mode_preserves_hoop_energy():
    # P3(2*z/h-1) vanishes at the three Gauss nodes. The averages of
    # u², (du/dz)², (d²u/dz²)², u*d²u/dz² are 1/7, 24/h², 1200/h⁴, 0.
    R, t, E, nu, h = 0.2, 0.006, 1.3e11, 0.2, 1 / 3
    K, _ = dynamics.CylindricalShell(R, t, E, nu)._segment(h, 1)
    q = np.array([-1.0, 0.0, -12 / h, 1.0, 0.0, -12 / h])
    membrane = E * t / (1 - nu**2)
    bending = membrane * t**2 / 12
    shear = E * t**3 / (24 * (1 + nu))
    expected = membrane / (7 * R**2) + bending * (1200 / h**4 + 1 / (7 * R**4))
    expected += shear * 96 / (h * R)**2
    np.testing.assert_allclose(q @ K @ q, np.pi * R * h * expected, rtol=1.0e-12)


def _oscillator(dt=0.01, steps=10, **kwargs):
    line = dmesh.create_interval(MPI.COMM_SELF, 4, [0.0, 2.0])
    q = fields.scalar_unknown(line, name="amplitude", value=1.0)
    R = operators.from_ufl(9 * q.value * q.test * ufl.dx, name="linear_limit", role="residual")
    return time.nonlinear_newmark(
        q, mass=operators.mass_operator(q), residual=R, dt=dt, steps=steps, **kwargs
    )


def test_newmark_matches_linear_limit_and_resumes_failed_increment(monkeypatch):
    step = _oscillator()
    np.testing.assert_allclose(step.state.a.value.x.array, -9.0, atol=1.0e-11)
    step.run(until_step=3)
    saved = [s.value.x.array.copy() for s in (step.state.u, step.state.v, step.state.a)]

    def fail():
        step.state.a_next.value.x.array[:] = -999.0
        raise RuntimeError("rejected")

    with monkeypatch.context() as patch:
        patch.setattr(step.problem, "solve", fail)
        with pytest.raises(RuntimeError, match="rejected"):
            step.run()
    assert step.completed_steps == 3
    for target, x in zip(("u", "v", "a"), saved):
        for suffix in ("", "_next"):
            np.testing.assert_array_equal(getattr(step.state, target + suffix).value.x.array, x)
    step.solve_result()
    np.testing.assert_allclose(step.state.u.value.x.array, np.cos(0.3), atol=1.0e-5)
    assert not step.operator_lifecycle_summary()["matrix_reused"]
    with pytest.raises(ValueError, match="Newmark"):
        _oscillator(parameters=time.generalized_alpha())


def test_bar_release_freezes_the_axial_strain_and_uses_point_inertia():
    line = dmesh.create_interval(MPI.COMM_SELF, 1, [0.0, 2.0])
    x = fields.scalar_unknown(line, name="x")
    y = fields.scalar_unknown(line, name="y")
    x.value.interpolate(lambda X: 0.03 * X[0])
    y.value.interpolate(lambda X: 0.2 * X[0])
    residual = dynamics.transverse_bar_residual(y, axial_rigidity=42.0, initial_axial=x)
    x.value.x.array[:] = 0.0
    fixed = constraints.fixed(y, on=mesh.face(line, axis=0, value=0.0))
    tip = mesh.face(line, axis=0, value=2.0)
    M = operators.from_ufl(2.0 * y.test * y.trial * tip.measure, name="mass")
    step = time.nonlinear_newmark(y, mass=M, residual=residual, steps=2, dt=0.01, constraints=[fixed])
    length = np.sqrt(1 + 0.2**2)
    expected = -42 * (0.03 + length - 1) * 0.2 / length / 2.0
    assert min(step.state.a.value.x.array) == pytest.approx(expected)
    step.run()
    assert max(step.state.u.value.x.array) < 0.4
    with pytest.raises(ValueError, match="acceleration"):
        time.nonlinear_newmark(
            y,
            mass=M,
            residual=residual,
            steps=2,
            dt=0.01,
            constraints=[fixed],
            initial_acceleration=lambda X: 1.0 + 0 * X[0],
        )


def test_prescribed_zero_acceleration_changes_first_accepted_endpoint():
    # For unit amplitude and zero velocity, the first implicit corrector with
    # supplied zero acceleration is u_1 = 1 / (1 + omega² dt² / 4).
    dt = 0.1
    step = _oscillator(dt=dt, steps=1, initial_acceleration=lambda X: 0.0 * X[0])
    step.run()
    np.testing.assert_allclose(step.state.u.value.x.array, 1.0 / (1.0 + 9.0 * dt**2 / 4))
    equilibrated = _oscillator(dt=dt, steps=1)
    equilibrated.run()
    assert not np.allclose(equilibrated.state.u.value.x.array, step.state.u.value.x.array)


def test_nonlinear_corrector_rejects_evolving_inertia():
    line = dmesh.create_interval(MPI.COMM_SELF, 2, [0.0, 1.0])
    q = fields.scalar_unknown(line, name="q")
    M = operators.from_ufl((1.0 + q.value**2) * q.trial * q.test * ufl.dx, name="moving_mass")
    R = operators.from_ufl(q.value * q.test * ufl.dx, name="force", role="residual")
    with pytest.raises(ValueError, match="fixed mass"):
        time.nonlinear_newmark(q, mass=M, residual=R, dt=0.01, steps=3)


def test_nonlinear_newmark_keeps_only_in_memory_resume(tmp_path):
    from agentfem import checkpointing
    from agentfem.validation import ModelValidationError

    step = _oscillator()
    step.run(until_step=2)
    assert step.summary()["checkpoint_capabilities"] is None
    assert checkpointing.preflight_contract(step) is None
    target = tmp_path / "restart"
    with pytest.raises(ModelValidationError, match="AFM-CHECKPOINT-001"):
        checkpointing.preflight_contract(step, checkpointing.every(1, directory=target))
    with pytest.raises(NotImplementedError, match="disk checkpoints"):
        step.save_checkpoint(target, portable=True)
    with pytest.raises(NotImplementedError, match="disk checkpoints"):
        step.load_checkpoint(target)
    assert not target.exists()
    assert step.completed_steps == 2
    step.run()
    np.testing.assert_allclose(step.state.u.value.x.array, np.cos(0.3), atol=1.0e-5)
