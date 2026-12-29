# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent virtual work and material limits on Q1 shells."""

from types import SimpleNamespace
import numpy as np
import pytest
from mpi4py import MPI
from agentfem import constitutive, fields, materials, mesh, operators
from agentfem.results._thin_structure import section_fields


def panel(warp=0.0):
    return fields.shell(
        mesh.mapped_grid(
            axes=([0.0, 2.0], [0.0, 1.0]),
            cell_type="quadrilateral",
            mapping=lambda p: np.vstack((p, warp * p[0] * p[1])),
            comm=MPI.COMM_SELF,
        )
    )


def section(angle=0.0, shear=(24.0, 8.0), ex=100.0, ey=40.0, g=12.0, offset=0.0):
    law = constitutive.orthotropic_plane_stress_2d(
        ex=ex, ey=ey, nuxy=0.25, gxy=g, density=1.0
    )
    return materials.laminate(
        [materials.ply(law, 0.2, angle=angle, transverse_shear=shear)],
        reference_surface_offset=offset,
    )


def stiffness(s, layup, normal=(0.0, 0.0, 1.0), **kw):
    return operators.laminated_shell_operator(
        s.trial, s.test, section=layup, direction=(1.0, 0.0, 0.0), normal=normal, **kw
    )


@pytest.mark.parametrize("angle,cross", [(45.0, 8.0), (-45.0, -8.0)])
def test_shear_work_signed_resultant_and_pressure(angle, cross):
    s = panel()
    K = stiffness(s, section(angle), shear_correction=0.75)
    s.displacement.interpolate(lambda x: np.array([0 * x[0], 0 * x[0], x[0]]))
    # Qx = k t (G13+G23)/2; Qy = k t (G13-G23) sin(2a)/2.
    assert operators.quadratic_form(K, s.value) == pytest.approx(2 * 0.75 * 0.2 * 16.0)
    step = SimpleNamespace(system=SimpleNamespace(stiffness=K))
    out = {f.name: f.x.array for f in section_fields(step, s.value)}
    np.testing.assert_allclose(
        out["SQ"], 0.75 * 0.2 * np.array([16.0, cross, 0.0]), atol=1.0e-11
    )
    with pytest.raises(ValueError, match="Section outputs"):
        section_fields(step, s.value, requested=["S_SP1"])
    p = operators.shell_pressure(s.test, pressure=3.0, outward_from=(0.0, 0.0, 2.0))
    assert operators.dual_product(p, s.value) == pytest.approx(-6.0)


@pytest.mark.parametrize("warp", [0.0, 0.17])
def test_isotropic_limit_with_nontrivial_motion(warp):
    s = panel(warp)
    s.value.x.array[:] = np.random.default_rng(917).normal(size=s.value.x.array.size)
    iso = operators.linear_shell_operator(
        s.trial, s.test, young=100.0, poisson=0.25, thickness=0.2, drilling_scale=0.01
    )
    K = stiffness(s, section(31.0, (40.0, 40.0), ey=100.0, g=40.0), drilling_scale=0.01)
    np.testing.assert_allclose(
        np.asarray(operators.action(iso, s.value)),
        np.asarray(operators.action(K, s.value)),
        rtol=1.0e-10,
        atol=1.0e-11,
    )


def test_drilling_and_offset():
    s = panel()
    s.displacement.interpolate(lambda x: np.array([x[1], 0 * x[0], 0 * x[0]]))
    for option, expected in [
        ("normal", 0.0),
        ("spin", 0.25 * 2 * 0.1 * 100 * 0.2**3 / 5),
    ]:
        K = stiffness(s, section(), drilling=option, drilling_scale=0.1)
        assert operators.quadratic_form(
            operators.shell_drilling_operator(K), s.value
        ) == pytest.approx(expected)
        assert operators.quadratic_form(K, s.value) == pytest.approx(
            2 * 0.2 * 12 + expected, abs=1.0e-11
        )
    s.displacement.interpolate(lambda x: np.array([x[0], 0 * x[0], -0.5 * x[0] ** 2]))
    s.rotation.interpolate(lambda x: np.array([0 * x[0], x[0], 0 * x[0]]))
    layup = section(offset=0.03)
    for sign in (1.0, -1.0):
        K = stiffness(s, layup, normal=(0.0, 0.0, sign))
        a, b, d = layup.abd()
        assert operators.quadratic_form(K, s.value) == pytest.approx(
            2 * (a + 2 * sign * b + d)[0, 0]
        )


def test_bad_plies_and_incompatible_spring():
    for bad in ((1.0, 0.0), (np.nan, 2.0), (3.0,)):
        with pytest.raises(ValueError, match="G13"):
            section(shear=bad)
    with pytest.raises(ValueError, match="G13"):
        stiffness(panel(), section(shear=None))
    with pytest.raises(ValueError, match="planar plate"):
        stiffness(panel(0.1), section(), drilling="normal")
    with pytest.raises(ValueError, match="direction"):
        s = panel(0.1)
        operators.laminated_shell_operator(
            s.trial,
            s.test,
            section=section(),
            normal=(0.0, 0.0, 1.0),
            direction=(-0.05, -0.1, 1.0),
        )


def test_nodal_force_and_moment_units_do_not_mix():
    s = panel()
    F = operators.stress_work_vector(s.displacement_test, np.diag([4.0, 0.0, 0.0]))
    forces, moments = s.split_dual(F.assemble_vector())
    assert np.max(abs(forces)) == pytest.approx(2.0)
    assert not moments.any()
    with pytest.raises(ValueError, match="owned"):
        s.split_dual(forces)
