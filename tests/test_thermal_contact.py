# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent uniform-face thermal contact checks."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import constitutive, constraints, fields, mesh, studies
from agentfem.time import thermal_contact as tc

T0 = 300.0
E, nu, alpha = 1.0e8, 0.2, 1.0e-4


def face(x, sign, n, *, height=0.3, shift=0.0, expansion=alpha):
    grid = mesh.rectangle(
        (x, shift),
        (x + 1.0, shift + height),
        (4, n),
        comm=MPI.COMM_SELF,
        cell_type="quadrilateral",
    )
    u = fields.displacement(grid)
    T = fields.temperature(grid)
    material = constitutive.thermoelastic(
        young=E,
        poisson=nu,
        thermal_expansion=expansion,
        density=1.0,
        specific_heat=10.0,
        conductivity=10.0,
        reference_temperature=T0,
    )
    outer = mesh.boundary(grid, mesh.plane("x", x if sign > 0 else x + 1.0))
    on = mesh.boundary(grid, mesh.plane("x", x + 1.0 if sign > 0 else x))
    supports = [
        constraints.fixed(u, on=outer, components=("x",)),
        constraints.fixed(
            u, location=lambda x: np.ones(x.shape[1], bool), components=("y",)
        ),
    ]
    return tc.face_response(
        u,
        T,
        material=material,
        study=studies.static_solid(dimension=2, assumption="plane_strain"),
        supports=supports,
        on=on,
        controlled=outer,
    )


@pytest.fixture(scope="module")
def pair():
    return face(0.0, 1, 2), face(1.001, -1, 3)


@pytest.mark.parametrize(
    "law,h",
    [
        ("perfect", np.inf),
        (5.0, 5.0),
        (([0.0, 1.0, 2.0], [0.0, 10.0, 10.0]), 10.0),
        (0.0, 0.0),
    ],
)
def test_steady_limit_and_reversed_flow(pair, law, h):
    # Equal materials and lengths: integrated temperature excess is 40 K m.
    p = (alpha * (1 + nu) / (1 - nu) * 40.0 - 0.001) / (
        2 * (1 + nu) * (1 - 2 * nu) / (E * (1 - nu))
    )
    expected = 40.0 / (0.2 + 1 / h) if h else 0.0
    for sign in (1, -1):
        result = tc.solve(
            *pair,
            temperatures=(T0 + 20 + 20 * sign, T0 + 20 - 20 * sign),
            conductance=law,
            dt=1.0,
            steps=40,
        )
        assert result.pressure[-1] == pytest.approx(p)
        assert result.gap[-1] == 0.0
        assert result.heat_flux[-1] == pytest.approx(expected * sign)
        assert result.first_temperature[-1] == pytest.approx(
            T0 + 20 + 20 * sign - expected * sign / 10
        )
        assert result.second_temperature[-1] == pytest.approx(
            T0 + 20 - 20 * sign + expected * sign / 10
        )


def test_open_switch_and_failed_trial(pair):
    args = dict(conductance="perfect", dt=0.5, steps=6)
    base = tc.solve(*pair, temperatures=(320.0, 320.0), **args)
    with pytest.raises(ValueError, match="kelvin"):
        tc.solve(
            *pair, temperatures=(lambda t: 320.0 if t < 1.0 else -1.0, 320.0), **args
        )
    replay = tc.solve(*pair, temperatures=(320.0, 320.0), **args)
    np.testing.assert_array_equal(base.pressure, replay.pressure)
    refined = tc.solve(*pair, temperatures=(320.0, 320.0), max_splits=3, **args)
    assert np.all(np.diff(refined.time) > 0)
    assert refined.time[refined.pressure > 0][0] < base.time[base.pressure > 0][0]
    cold = tc.solve(*pair, temperatures=(T0 + 1.0, T0), **args)
    assert not np.any(cold.pressure) and not np.any(cold.heat_flux)


def test_admission(pair):
    args = dict(temperatures=(320.0, 300.0), dt=0.1, steps=2)
    for wrong in [
        pair[0],
        face(1.0, -1, 2, shift=0.2),
        face(1.0, -1, 2, height=0.2),
        face(0.9, -1, 2),
    ]:
        with pytest.raises(ValueError, match="normals|centroids"):
            tc.solve(pair[0], wrong, conductance="perfect", **args)
    for wrong in [
        -1.0,
        ([0.0, 1.0, 2.0], [0.0, 1.0, 4.0]),
        ([0.0, 1.0, 2.0], [0.0, 2.0, 1.0]),
    ]:
        with pytest.raises(ValueError, match="onductance"):
            tc.solve(*pair, conductance=wrong, **args)


def test_multiple_branch_policy_and_cutback():
    # With one expanding side the transfer of heat can close an initially
    # open trial, or reopen a closed trial. Never accept a tensile reaction.
    a = face(0.0, 1, 1, expansion=0.0)
    b = face(1.001, -1, 1)
    args = dict(temperatures=(380.0, 300.0), dt=100.0, steps=1)
    for law in ["perfect", 100.0, ([0.0, 1.0e5], [0.0, 200.0])]:
        with pytest.raises(ArithmeticError, match="branch"):
            tc.solve(a, b, conductance=law, **args)
        result = tc.solve(a, b, conductance=law, branch="open_first", **args)
        assert (
            result.competing_trial[-1]
            and result.gap[-1] > 0
            and result.heat_flux[-1] == 0.0
        )
    insulated = tc.solve(a, b, conductance=0.0, **args)
    assert not insulated.competing_trial[-1]
    # The sole expanding side below cannot remain closed for a perfect
    # thermal tie. No admissible branch at this increment.
    with pytest.raises(ArithmeticError, match="branch"):
        tc.solve(
            a, b, conductance="perfect", temperatures=(300.0, 308.0), dt=100.0, steps=1
        )


def test_three_dimensional_z_face_response():
    # Face normal comes from the mesh, not from a particular Cartesian axis.
    grid = mesh.cuboid(
        (0.0, 0.0, 0.0),
        (0.2, 0.3, 0.5),
        (1, 1, 2),
        cell_type="hexahedron",
        comm=MPI.COMM_SELF,
    )
    u, T = fields.displacement(grid), fields.temperature(grid)
    outer = mesh.boundary(grid, mesh.plane("z", 0.0))
    exchange = mesh.boundary(grid, mesh.plane("z", 0.5))
    material = constitutive.thermoelastic(
        young=E,
        poisson=nu,
        density=1.0,
        thermal_expansion=alpha,
        conductivity=10.0,
        specific_heat=10.0,
        reference_temperature=T0,
    )
    side = tc.face_response(
        u,
        T,
        material=material,
        study=studies.static_solid(dimension=3),
        on=exchange,
        controlled=outer,
        supports=[
            constraints.fixed(u, on=outer, components=("z",)),
            constraints.fixed(
                u, location=lambda x: np.ones(x.shape[1], bool), components=("x", "y")
            ),
        ],
    )
    np.testing.assert_allclose(side.normal, [0.0, 0.0, 1.0], atol=1.0e-12)
    assert side.area == pytest.approx(0.06)
    assert side.compliance == pytest.approx(
        0.5 * (1 + nu) * (1 - 2 * nu) / (E * (1 - nu))
    )
    assert side.expansion.sum() == pytest.approx(0.5 * alpha * (1 + nu) / (1 - nu))
