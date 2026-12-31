# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent controls for named supports, pressure work and load readback."""

from mpi4py import MPI
import numpy as np
import pytest
import ufl

from agentfem import dynamics, fields, mesh, results


def _annulus(*, inner=True, harmonic=1):
    grid = mesh.rectangle(
        (0.25, -1.0), (0.75, 1.0), (2, 4), cell_type="quadrilateral", comm=MPI.COMM_SELF
    )
    p = fields.scalar_unknown(grid)
    fluid = dynamics.FourierAnnulus(
        p, density=830., sound_speed=1250., harmonic=harmonic,
        inner=dynamics.CylindricalShell(.248, .004, 1.1e11, .23) if inner else None,
        outer=dynamics.CylindricalShell(.753, .006, 1.6e11, .29),
    )
    return fluid, p


def test_one_compliant_wall_pressure_work_and_support_mirror():
    def run(end):
        fluid, p = _annulus(inner=False)
        fluid.fix("outer", at=end, components="slope")
        fluid.spring("outer", at=end, components="radial", stiffness=1.3e6)
        wet = fluid.solve_modes(modes=2)
        assert len(wet.wall_dofs) == 14
        assert all(side == "outer" for side, _, _ in wet.wall_dofs)
        # Static virtual translation u_r=1, u_t=-1 has zero strain.
        # Hence the single spring balances the exact integral of linear pressure.
        r, z = p.space.tabulate_dof_coordinates()[:, :2].T
        ids = np.flatnonzero(np.isclose(r, .75))
        trace = wet.pressure.modes[ids[np.argsort(z[ids])]]
        force = np.pi * .75 * .5 * (trace[:-1] + trace[1:]).sum(axis=0) / 2
        station = z.min() if end == "bottom" else z.max()
        node = wet.wall_dofs.index(("outer", station, "radial"))
        np.testing.assert_allclose(wet.displacement[node] * 1.3e6, force, rtol=1.e-8)
        return wet.pressure.frequencies
    np.testing.assert_allclose(run("bottom"), run("top"), rtol=1.e-9)


def test_ground_and_link_on_different_stations_and_components():
    fluid, _ = _annulus()
    fluid.spring("outer", to="inner", at=0., components="tangential", stiffness=2.e6)
    with pytest.raises(ValueError, match="translation"):
        fluid.solve_modes()
    fluid.fix("inner", at="top", components="radial")
    linked = fluid.solve_modes()
    fluid.spring("outer", at="bottom", components="radial", stiffness=4.e6)
    assert fluid.solve_modes().pressure.frequencies[0] > linked.pressure.frequencies[0]
    with pytest.raises(ValueError, match="distinct compliant"):
        fluid.spring("outer", to="outer", at="top", components="radial", stiffness=1.)
    with pytest.raises(ValueError, match="components"):
        fluid.fix("inner", at="bottom", components="axial")
    fluid.fix("outer", at=.1, components="slope")
    with pytest.raises(ValueError, match="exactly one"):
        fluid.solve_modes()


def test_closed_rigid_side_and_unrestrained_second_harmonic():
    fluid, _ = _annulus(inner=False, harmonic=2)
    with pytest.raises(ValueError, match="compliant wall"):
        fluid.fix("inner", at="bottom", components="slope")
    assert fluid.solve_modes().pressure.frequencies[0] > 0


def test_owned_nodal_loads_on_non_joint_field():
    _, p = _annulus()
    load = results.nodal_loads(3. * p.test * ufl.dx)
    assert load.shape == (15,)
    assert load.sum() == pytest.approx(3.)
    assert load.max() == pytest.approx(4 * load.min())
    with pytest.raises(ValueError, match="linear load"):
        results.nodal_loads(p.trial * p.test * ufl.dx)
