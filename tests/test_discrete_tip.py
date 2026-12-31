# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests on an independent split disk; coincident upper/lower trace coordinates."""
import json

import basix
from dolfinx import fem
import numpy as np
import pytest

from agentfem import fracture, mesh, units
from agentfem._discrete_tip import _reconstruction


def disk():
    n = 32
    arc = np.linspace(-np.pi, np.pi, n + 1)
    rays = np.column_stack((np.cos(arc), np.sin(arc)))
    rays[[0, -1], 1] = 0.
    xy = np.vstack([np.zeros((1, 2))] + [r*r*rays for r in range(1, 11)])
    cells = [[0, i, i+1] for i in range(1, n+1)]
    for j in range(9):
        for i in range(1+j*(n+1), (j+1)*(n+1)):
            k = i+n+1
            cells.extend([[i, k, k+1], [i, k+1, i+1]])
    return mesh.from_arrays(coordinates=xy, cells=np.asarray(cells), cell_type="triangle")


@pytest.mark.parametrize("assumption", ["plane_stress", "plane_strain"])
def test_discrete_rotated_modes_and_rigid_translation(assumption):
    d = disk()
    angle = .4
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    d.geometry.x[:, :2] = d.geometry.x[:, :2] @ rot.T
    tip = fracture.crack_set(fracture.segment("a", start=tuple(-rot[:, 0]), end=(0., 0.))).tip("a:end")
    mat = fracture.linear_elastic_fracture_material(young_modulus=1800., poisson_ratio=.23,
                                                      assumption=assumption)
    ref = fracture.WilliamsField2D(tip, mat, k_i=12., k_ii=-5.)
    V = fem.functionspace(d, ("P", 2, (2,)))
    u = fem.Function(V)
    z = u.x.array.reshape(-1, 2)
    xy = V.tabulate_dof_coordinates()[:, :2]
    for ids in V.dofmap.list:
        side = "upper" if xy[ids].mean(axis=0) @ rot[:, 1] > 0 else "lower"
        ids = ids[np.linalg.norm(xy[ids], axis=1) > 1e-12]
        z[ids] = ref.displacement(xy[ids], side=side)
    z += [.02, -.1]
    with pytest.raises(ValueError, match="not equilibrated"):
        fracture.discrete_tip_integrals(displacement=u, material=mat, tip=tip, layers=6)
    # An interpolation of the exact field has spurious nodal residuals.
    # Solve elastic equilibrium with only the outer displacement prescribed.
    from agentfem import constitutive, studies
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import spsolve
    import ufl
    study = studies.static_solid(dimension=2, assumption=assumption)
    law = constitutive.isotropic_elastic(young=mat.young_modulus, poisson=.23, density=1.)
    sig = constitutive.stress(ufl.TrialFunction(V), law, study=study)
    form = fem.form(ufl.inner(sig, ufl.grad(ufl.TestFunction(V))) * ufl.dx(degree=4))
    matrix = fem.assemble_matrix(form)
    K = csr_matrix(matrix.to_scipy().tocsr())
    free = np.flatnonzero(np.repeat(np.linalg.norm(xy, axis=1) < 99., 2))
    u.x.array[free] -= spsolve(K[free, :][:, free], (K @ u.x.array)[free])
    args = dict(displacement=u, material=mat, tip=tip)
    v = fracture.discrete_tip_integrals(**args, layers=6)
    np.testing.assert_allclose([v.k_i, v.k_ii], [12., -5.], rtol=.015, err_msg=str(v))
    assert v.j == pytest.approx(169/mat.effective_modulus, rel=.02)
    assert v.j_modes == pytest.approx(v.j, rel=.03)
    paths = fracture.discrete_tip_study(**args, layers=[3, 4, 6])
    assert paths.at(6) == v
    data = paths.summary()
    assert data["layers"] == (3, 4, 6)
    assert 0 < data["K_relative_diameter"] < .05
    assert 0 < data["J_relative_span"] < .05
    assert max(data["relative_energy_mismatch"]) < .05
    assert "modes" not in data
    audit = paths.summary(diagnostics=True, units=units.n_mm_mpa())
    assert audit["tip"]["tip_id"] == "a:end"
    assert audit["material"]["assumption"] == assumption
    assert audit["units"]["length"] == "mm"
    assert audit["units"]["J"] == "N/mm"
    assert audit["units"]["K"] == "MPa*sqrt(mm)"
    assert max(audit["relative_residual"]) < 1.e-6
    for name, target in (("I", 12.), ("II", -5.)):
        terms = audit["modes"][name]
        signed = np.subtract(terms["raw"], terms["work_correction"])/np.sqrt(terms["j_ratio"])
        np.testing.assert_allclose(signed, data["K_"+name], rtol=1.e-13)
        assert signed[-1] == pytest.approx(target, rel=.015)
    json.dumps(audit, allow_nan=False)
    with pytest.raises(ValueError, match="increasing"):
        fracture.discrete_tip_study(**args, layers=[3, 3])
    with pytest.raises(ValueError, match="layers=10"):
        fracture.discrete_tip_study(**args, layers=[3, 10])
    with pytest.raises(ValueError, match="lips|transition"):
        fracture.discrete_tip_integrals(**args, layers=10)
    with pytest.raises(ValueError, match="three"):
        fracture.discrete_tip_integrals(**args, layers=4, quadrature={"quadrature_degree": 1})


def test_unloaded_patch_has_zero_balance_and_finite_energy_closure():
    d = disk()
    u = fem.Function(fem.functionspace(d, ("P", 1, (2,))))
    tip = fracture.segment("a", start=(-1., 0.), end=(0., 0.)).tips[-1]
    mat = fracture.linear_elastic_fracture_material(young_modulus=100., poisson_ratio=.2)
    study = fracture.discrete_tip_study(displacement=u, tip=tip, material=mat, layers=[2, 4])
    values = study.summary(diagnostics=True)
    assert values["relative_residual"] == values["relative_energy_mismatch"] == [0., 0.]
    assert values["J_relative_span"] == values["K_relative_diameter"] == 0.
    json.dumps(values, allow_nan=False)


def test_unsigned_and_signed_recovery_are_affine_exact():
    e = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 2)
    for order in [3, 5]:
        x, w = basix.make_quadrature(e.cell_type, order)
        B = _reconstruction(e, x, np.array([w, 3*w]), 1e-3)
        for A in B:
            np.testing.assert_allclose(A @ (1 + x), 1 + e.points, atol=1e-10, rtol=1e-10)
