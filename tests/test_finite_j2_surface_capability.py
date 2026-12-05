# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""An embedded surface gets an actionable reason, never a solid/shell switch."""
import basix.ufl
import numpy as np
import pytest
import ufl
from dolfinx import mesh as dm
from mpi4py import MPI

from agentfem import constitutive, fields, mesh, models, studies


@pytest.mark.parametrize("clamped", (False, True))
def test_embedded_surface_j2_capability_and_build_explain_missing_shell(clamped):
    coordinates = np.array(((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (1., 1., 0.)))
    element = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(3,))
    domain = dm.create_mesh(MPI.COMM_SELF, np.array(((0, 1, 2, 3),), dtype=np.int64),
                            ufl.Mesh(element), coordinates)
    model = models.create(study=studies.static_solid(dimension=3, nonlinear=True), mesh=domain)
    displacement = model.field(fields.displacement(domain))
    material = model.material(constitutive.finite_strain_j2_logarithmic(
        young=1000., poisson=.3, yield_stress=2., hardening_modulus=100.))
    if clamped:
        left = mesh.boundary(domain, lambda x: np.isclose(x[0], 0.), name="left")
        model.clamp(displacement, on=left)
    before_geometry = domain.geometry.x.copy()
    before_solution = displacement.value.x.array.copy()
    report = models.step_capability(model, target=displacement, options={"material": material})
    assert not report["supported"] and not report["ready"]
    assert any(item["message"].startswith("AFM-J2-SHELL-SCOPE:")
               for item in report["rejection_reasons"])
    with pytest.raises(NotImplementedError, match="AFM-J2-SHELL-SCOPE"):
        model.step(target=displacement, material=material)
    np.testing.assert_array_equal(domain.geometry.x, before_geometry)
    np.testing.assert_array_equal(displacement.value.x.array, before_solution)
