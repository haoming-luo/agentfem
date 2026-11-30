# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""The same tabulated material in the existing axisymmetric structural route."""

import numpy as np
import pytest
from mpi4py import MPI
from scipy.optimize import brentq

from agentfem import constitutive, fields, mesh, models, solvers, steps, studies


@pytest.mark.parametrize("cell_type", ["triangle", "quadrilateral"])
def test_tabulated_axisymmetric_uniaxial_equilibrium(cell_type):
    domain = mesh.rectangle((0., 0.), (1., 1.), (2, 2),
                            cell_type=cell_type, comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(
        dimension=2, assumption="axisymmetric", nonlinear=True), mesh=domain)
    u = model.field(fields.displacement(domain))
    law = constitutive.J2TabulatedIsotropicHardening(210000., .3,
        constitutive.TabulatedIsotropicHardening((0., .002, .01), (200., 240., 280.)))
    model.material(law)
    model.fix(u, on=mesh.face(domain, axis="x", value=0., tag=1), component=0, value=0.)
    model.fix(u, on=mesh.face(domain, axis="y", value=0., tag=2), component=1, value=0.)
    extension = .008
    model.fix(u, on=mesh.face(domain, axis="y", value=1., tag=3), component=1, value=extension)
    step = model.step(target=u, incrementation=steps.fixed(8), progress=False,
        solver_options=solvers.newton(relative_tolerance=1.e-10, absolute_tolerance=1.e-10,
                                      maximum_iterations=30, line_search="backtracking"))
    step.solve()
    p = brentq(lambda p: law.young*(extension-p)-law.current_yield_stress(p),
               0., extension, xtol=5.e-324, rtol=1.e-14)
    stress = step.state.stress.values.reshape(-1, 3, 3)
    # _axisymmetric.strain embeds (u_r,u_z) in tensor order (r,theta,z).
    np.testing.assert_allclose(stress[:, 2, 2], law.current_yield_stress(p), rtol=1.e-8)
    np.testing.assert_allclose(stress[:, (0, 1), (0, 1)], 0., atol=1.e-8)
    np.testing.assert_allclose(step.state.equivalent_plastic_strain.values, p, rtol=1.e-8)
    # Constant axial strain and free radial contraction imply a uniform field;
    # no commercial result or discretization-specific golden value is used.
