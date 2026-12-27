# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Read meridional displacements and 3D stress by physical label, without a writer."""

import numpy as np
import pytest
from mpi4py import MPI
from agentfem import constitutive, constraints, fields, mesh, models, results, steps, studies


def test_confined_cylinder_physical_stress_axes():
    g = mesh.rectangle((1., 0.), (2., .2), (32, 1),
                       cell_type="quadrilateral", comm=MPI.COMM_SELF)
    m = models.create(study=studies.static_solid(dimension=2, assumption="axisymmetric"), mesh=g)
    u = m.field(fields.displacement(g, degree=2))
    m.material(constitutive.isotropic_elastic(young=1000., poisson=.3, density=1.))
    m.constraint(constraints.axisymmetric_plane_strain(u))
    m.pressure(10., on=mesh.face(g, axis="x", value=1.))
    result = m.step(target=u).solve_result()
    stress = result.fields["S"]
    assert stress.processing["component_names"][4] == "θθ"
    radius = 1. + 10.5 / 32.
    p = np.array([[radius, .1]])
    # Lamé solution: A=10/3, B=40/3, plane strain gives s_zz=2*nu*A.
    for name, exact in [
        ("θθ", 10./3. + 40./(3.*radius**2)),
        ("thetatheta", 10./3. + 40./(3.*radius**2)),
        ("rr", 10./3. - 40./(3.*radius**2)),
        ("ZZ", 2.), (8, 2.), ((2, 2), 2.),
    ]:
        sampled = results.sample_points(stress, p, component=name)
        np.testing.assert_allclose(sampled, [exact], rtol=1.e-3)
    z = results.sample_points(u, p, component="Z", study=m.study)
    np.testing.assert_allclose(z, 0., atol=1.e-11)
    with pytest.raises(ValueError, match="available"):
        results.sample_points(stress, p, component="YY")
    with pytest.raises(ValueError, match="component_names"):
        results.component(u, "Z")
    with pytest.raises(ValueError, match="Invalid component"):
        results.component(stress, (-1, -1))


def test_axial_integration_point_selection_requires_no_export():
    g = mesh.rectangle((0., 0.), (1., 1.), (2, 2),
                       cell_type="quadrilateral", comm=MPI.COMM_SELF)
    m = models.create(study=studies.static_solid(
        dimension=2, assumption="axisymmetric", nonlinear=True), mesh=g)
    u = m.field(fields.displacement(g))
    m.material(constitutive.chaboche(young=200000., poisson=.3, yield_stress=300.,
                                    backstresses=[(2000., 0.)]))
    m.fix(u, on=mesh.face(g, axis="x", value=0.), component=0)
    m.fix(u, on=mesh.face(g, axis="y", value=0.), component=1)
    m.fix(u, on=mesh.face(g, axis="y", value=1.), component=1, value=-.006)
    step = m.step(target=u, incrementation=steps.fixed(1), progress=False)
    result = step.solve_result()
    stress = result.fields["S"]
    axial = results.component(stress, "zz")
    np.testing.assert_allclose(axial, -(300. + 2000.*.006) / 1.01, rtol=1.e-7)
    np.testing.assert_allclose(results.component(stress, "θθ"), 0., atol=1.e-6)
    np.testing.assert_equal(axial, results.component(step.state.stress, "ZZ", study=m.study))
    with pytest.raises(ValueError, match="recovery"):
        results.sample_points(stress, [[.5, .5]], component="ZZ")
