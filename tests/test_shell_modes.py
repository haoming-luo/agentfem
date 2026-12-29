# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent shell inertia, mixed support identity and modal result checks."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import fields, mesh, models, operators, studies
from agentfem.operators.identity import modal_executable_identity


def panel(quad=False):
    grid = mesh.mapped_grid(
        axes=(np.linspace(0.0, 2.0, 5), np.linspace(0.0, 1.0, 4)),
        cell_type="quadrilateral" if quad else "triangle",
        mapping=lambda p: np.vstack((p, 0 * p[0])),
        comm=MPI.COMM_SELF,
    )
    model = models.create(mesh=grid, study=studies.modal_solid(dimension=3))
    s = model.field(fields.shell(grid, interpolation=None if quad else "DKT"))
    K = operators.linear_shell_operator(
        s.trial, s.test, young=2.0e6, poisson=0.25, thickness=0.04
    )
    return model, s, K


def mass(s, rho=2.0, inertia=None):
    return operators.linear_shell_mass_operator(
        s.trial, s.test, density=rho, thickness=0.04, inertia=inertia
    )


def test_projected_rotary_inertia_and_zero_drilling():
    _, s, _ = panel()
    M = mass(s)
    s.rotation.interpolate(
        lambda x: np.array([3 + 0 * x[0], 4 + 0 * x[0], 17 + 0 * x[0]])
    )
    assert operators.quadratic_form(M, s.value) == pytest.approx(
        2 * 2 * 0.04**3 / 12 * 25
    )
    assert operators.quadratic_form(
        mass(s, inertia="isotropic"), s.value
    ) == pytest.approx(2 * 2 * 0.04**3 / 12 * (25 + 17**2))


def test_hermite_triangle_recovers_quadratic_normal_motion_at_edge_midpoints():
    # w=x², theta_y=-2x. Three edge points per facet, area/3 weights.
    model, s, _ = panel()
    s.displacement.interpolate(lambda x: np.vstack((0 * x[0], 0 * x[0], x[0] ** 2)))
    s.rotation.interpolate(lambda x: np.vstack((0 * x[0], -2 * x[0], 0 * x[0])))
    grid = s.value.function_space.mesh
    x = grid.geometry.x[grid.geometry.dofmaps[0], 0]
    mid = 0.5 * (x + np.roll(x, 1, axis=1))
    target = 2 * 0.04 * 2 * np.mean(mid**4)
    assert operators.quadratic_form(
        mass(s, inertia="hermite"), s.value
    ) == pytest.approx(target)
    assert operators.quadratic_form(mass(s), s.value) != pytest.approx(target)
    with pytest.raises(ValueError, match="hermite"):
        mass(panel(True)[1], inertia="hermite")


def test_mixed_identity_distinguishes_displacement_and_rotation_and_dg_data():
    model, s, K = panel()
    M = mass(s)
    for name, field in (("translation", s.displacement), ("rotation", s.rotation)):
        model.fix(field, on=mesh.plane("x", 0.0), component="x", name=name)

    def identify(bc):
        identity = modal_executable_identity(
            stiffness=K, mass=M, solution=s.value, bcs=[bc]
        )
        assert identity["complete"]
        return identity["fingerprint"]

    from agentfem import constraints

    a, b = constraints.dirichlet_constraints(model.constraints)
    v = identify(a.bc)
    assert identify(b.bc) != v
    xi = next(
        c for c in K.expression.coefficients() if c.name == "reference_coordinates"
    )
    xi.x.array[0] += 0.1
    assert identify(a.bc) != v


@pytest.mark.parametrize("quad", [False, True])
def test_shell_modal_public_step_and_density_scaling(quad):
    pytest.importorskip("slepc4py")
    model, s, K = panel(quad)
    for name, field in (("translation", s.displacement), ("rotation", s.rotation)):
        model.fix(field, on=mesh.plane("x", 0.0), components=("x", "y", "z"), name=name)
    if not quad:
        # Normal drilling is not a kinematic degree of freedom of a planar DKT.
        model.fix(
            s.rotation, location=lambda x: x[0] > 0.0, component="z", name="no_drill"
        )
    frequencies = []
    for rho in (2.0, 8.0):
        step = model.step(target=s, K=K, M=mass(s, rho), modes=2)
        result = step.solve_result()
        for field in ("Mode_1", "Mode_1_UR"):
            assert result.field(field).ufl_shape == (3,)
            assert np.linalg.norm(result.field(field).x.array) > 0.0
        frequencies.append(result.quantity("frequencies"))
    np.testing.assert_allclose(frequencies[0], 2 * frequencies[1], rtol=1e-7)
    # Rayleigh principle: a free end that moves in the first mode, when
    # propped transversely, raises its frequency at fixed material and mesh.
    model.fix(s.displacement, on=mesh.plane("x", 2.0), component="z", name="prop")
    propped = model.step(target=s, K=K, M=mass(s), modes=2).solve_result()
    assert propped.quantity("frequencies")[0] > frequencies[0][0]
    with pytest.raises(ValueError, match="AFM-MODAL-SPACE"):
        model.step(target=s, K=K, M=mass(panel(not quad)[1]), modes=2)
