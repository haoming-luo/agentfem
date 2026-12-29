# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Membrane and pressure work, and an independent constrained spectrum."""

import numpy as np
import pytest
from mpi4py import MPI
from scipy.linalg import eigvalsh

from agentfem import constraints, fields, mesh, models, operators, studies
from agentfem.backends._serial_stability import critical_modes


def panel(cell):
    grid = mesh.mapped_grid(
        axes=(np.linspace(0.0, 2.0, 5), [0.0, 0.5, 1.0]),
        mapping=lambda p: np.vstack((p, p[0] * 0.0)),
        cell_type="quadrilateral" if cell == "Q8" else cell,
        comm=MPI.COMM_SELF,
    )
    model = models.create(
        mesh=grid, study=studies.buckling_solid(dimension=3, assumption="shell")
    )
    s = model.field(
        fields.shell(grid, interpolation={"Q8": "Q8", "triangle": "DKT"}.get(cell))
    )
    K = operators.linear_shell_operator(
        s.trial, s.test, young=1000.0, poisson=0.0, thickness=0.1
    )
    s.displacement.interpolate(lambda x: np.array([-0.02 * x[0], 0 * x[0], 0 * x[0]]))
    return model, s, K


@pytest.mark.parametrize("cell", ["triangle", "quadrilateral", "Q8"])
def test_area_and_direction_derivatives(cell):
    _, s, K = panel(cell)
    positive = operators.shell_pressure(s.test, pressure=3.0, normal=(0.0, 0.0, 1.0))
    negative = operators.shell_pressure(
        s.test, pressure=3.0, outward_from=(0.0, 0.0, 1.0)
    )
    dead = operators.shell_geometric_stiffness(K, s)
    plus = operators.shell_geometric_stiffness(K, s.value, follower_pressure=positive)
    minus = operators.shell_geometric_stiffness(K, s, follower_pressure=negative)
    # Reuse the field as a perturbation: the prestress must stay frozen.
    # Nxx=-2 on area 2. w=(x,0,1) stretches the surface, d(n da)=e_z da.
    s.displacement.interpolate(lambda x: np.array([x[0], 0 * x[0], 1 + 0 * x[0]]))
    assert operators.quadratic_form(dead, s.value) == pytest.approx(-4.0)
    assert operators.quadratic_form(plus, s.value) == pytest.approx(-4.0 - 6.0)
    assert operators.quadratic_form(minus, s.value) == pytest.approx(-4.0 + 6.0)
    # w=(1,0,x) tilts it, d(n da)=-e_x da; pressure work changes sign.
    s.displacement.interpolate(lambda x: np.array([1 + 0 * x[0], 0 * x[0], x[0]]))
    assert operators.quadratic_form(plus, s.value) == pytest.approx(-4.0 + 6.0)
    with pytest.raises(ValueError, match="uniform shell pressure"):
        operators.shell_geometric_stiffness(K, s, follower_pressure=2 * positive)
    with pytest.raises(ValueError, match="original linear shell"):
        operators.shell_geometric_stiffness(K + K, s)


def sparse(op):
    from scipy.sparse import csr_matrix

    A = op.assemble_matrix()
    if not hasattr(A, "getValuesCSR"):
        return A
    try:
        return csr_matrix(A.getValuesCSR()[::-1], shape=A.getSize(), copy=True)
    finally:
        A.destroy()


@pytest.mark.parametrize("cell", ["quadrilateral", "Q8"])
def test_shell_mode_selection_and_displacement_rotation(cell):
    model, s, K = panel(cell)
    for field, name in ((s.displacement, "u"), (s.rotation, "r")):
        model.fix(field, on=mesh.plane("x", 0.0), components=("x", "y", "z"), name=name)
    fixed = np.concatenate(
        [
            c.bc.dof_indices()[0]
            for c in constraints.dirichlet_constraints(model.constraints)
        ]
    )
    A = sparse(K)
    # Two edges along the clamp include two extra midpoints for S2.
    assert len(np.unique(fixed)) == 6 * (5 if cell == "Q8" else 3)
    G = sparse(operators.shell_geometric_stiffness(K, s))
    free = np.setdiff1d(np.arange(A.shape[0]), fixed)
    mu = eigvalsh(-G[free][:, free].toarray(), A[free][:, free].toarray())
    roots = 1.0 / mu[-2:][::-1]
    shift = roots[1] * 1.01
    assert roots[1] > roots[0] * 1.01
    for target, expected in [(0.0, roots[0]), (shift, roots[1])]:
        solved = model.step(
            target=s,
            K=K,
            reference_displacement=s,
            reference_name="compression",
            modes=1,
            target_factor=target,
        ).solve_result()
        assert solved.quantity("load_factors") == pytest.approx([expected], rel=1.0e-7)
        assert solved.quantity("relative_residuals")[0] < 1.0e-7
        for name in ["Buckling_mode_1", "Buckling_mode_1_UR"]:
            assert solved.field(name).ufl_shape == (3,)
        serial, _ = critical_modes(
            A,
            G,
            free,
            modes=1,
            tolerance=1.0e-9,
            maximum_iterations=1000,
            target_factor=target,
        )
        assert serial[0][0] == pytest.approx(expected, rel=1.0e-7)
    with pytest.raises(ValueError, match="target load factor"):
        model.step(
            target=s,
            K=K,
            reference_displacement=s,
            reference_name="compression",
            target_factor=-1.0,
        )


@pytest.mark.parametrize("skew", [0.0, 0.32])
def test_q8_free_patch_rank_and_work(skew):
    grid = mesh.mapped_grid(
        axes=([0.0, 2.0], [0.0, 1.0]),
        mapping=lambda p: np.array([p[0] + skew * p[1], p[1], 0 * p[1]]),
        cell_type="quadrilateral",
        comm=MPI.COMM_SELF,
    )
    s = fields.shell(grid, interpolation="Q8")
    K = operators.linear_shell_operator(
        s.trial, s.test, young=1000.0, poisson=0.25, thickness=0.1
    )
    A = sparse(K).toarray()
    assert A.shape == (48, 48)
    eigen = eigvalsh(A)
    assert np.max(abs(eigen[:6])) < 1.0e-10 * eigen[-1]
    assert eigen[6] > 1.0e-8 * eigen[-1]
    # A rigid translation plus arbitrary spin: u=a+omega cross x.
    s.displacement.interpolate(
        lambda x: np.array([2 - 3 * x[1], -1 + 3 * x[0], 0.4 + x[1] - 2 * x[0]])
    )
    s.rotation.interpolate(
        lambda x: np.array([1 + 0 * x[0], 2 + 0 * x[0], 3 + 0 * x[0]])
    )
    np.testing.assert_allclose(A @ s.value.x.array, 0.0, atol=1.0e-10)
    # Constant membrane strain with Poisson contraction.
    s.displacement.interpolate(lambda x: np.array([x[0], -0.25 * x[1], 0 * x[0]]))
    s.rotation.interpolate(lambda x: np.zeros_like(x))
    assert operators.quadratic_form(K, s.value) == pytest.approx(2 * 1000 * 0.1)
    # Exact quadratic displacement and rotation give unit curvature, zero shear.
    s.displacement.interpolate(
        lambda x: np.array([0 * x[0], 0 * x[1], -0.5 * x[0] ** 2])
    )
    s.rotation.interpolate(lambda x: np.array([0 * x[0], x[0], 0 * x[0]]))
    assert operators.quadratic_form(K, s.value) == pytest.approx(
        2 * 1000 * 0.1**3 / (12 * (1 - 0.25**2))
    )


def test_q8_warp_not_admitted():
    grid = mesh.mapped_grid(
        axes=([0.0, 2.0], [0.0, 1.0]),
        mapping=lambda p: np.vstack((p, 0.03 * p[0] * p[1])),
        cell_type="quadrilateral",
        comm=MPI.COMM_SELF,
    )
    s = fields.shell(grid, interpolation="Q8")
    with pytest.raises(ValueError, match="planar"):
        operators.linear_shell_operator(
            s.trial, s.test, young=1000.0, poisson=0.25, thickness=0.1
        )
    with pytest.raises(ValueError, match="planar"):
        operators.shell_pressure(s.test, pressure=1.0, normal=(0.0, 0.0, 1.0))


def test_q8_through_thickness_bending_and_bad_pressure_rejection():
    from types import SimpleNamespace
    from agentfem.results._thin_structure import section_fields

    model, s, K = panel("Q8")
    s.displacement.interpolate(
        lambda x: np.array([0 * x[0], 0 * x[0], -0.5 * x[0] ** 2])
    )
    s.rotation.interpolate(lambda x: np.array([0 * x[0], x[0], 0 * x[0]]))
    step = SimpleNamespace(system=SimpleNamespace(stiffness=K))
    layers = section_fields(step, s.value, requested=("S_SP1", "S_SP2", "S_SP3"))
    for stress, expected in zip(layers, (-50.0, 0.0, 50.0), strict=True):
        np.testing.assert_allclose(
            stress.x.array.reshape(-1, 9)[:, 0], expected, atol=1.0e-9
        )
    load = operators.shell_pressure(s.test, pressure=2.0, normal=(0.0, 0.0, 1.0))
    options = dict(
        K=K,
        reference_displacement=s,
        reference_name="equilibrium",
        follower_pressure=2 * load,
    )
    assert not models.step_capability(model, target=s, options=options)["supported"]
    with pytest.raises(NotImplementedError):
        model.step(target=s, **options)
