# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytical DKT patch, pressure work, face orientation and catalog checks."""
import numpy as np
import pytest
from mpi4py import MPI

from agentfem import constitutive, fields, materials, mesh, models, operators, studies


def _laminate():
    # No Poisson contraction: global XX resultant can be checked by hand.
    plies = []
    for E in (1000., 3000.):
        law = constitutive.orthotropic_plane_stress_2d(
            ex=E, ey=400., nuxy=0., gxy=130., density=1.)
        plies.append(materials.ply(law, .1, name=f"ply{len(plies)}"))
    return materials.laminate(plies)


def _surface(reverse=False):
    points = np.array([[0., 0., 0.], [2., 0., 0.], [2., 1., 0.], [0., 1., 0.]])
    cells = np.array([[0, 1, 2], [2, 3, 0]], dtype=np.int64)
    if reverse:
        cells[1] = cells[1, ::-1]
    return mesh.from_arrays(cells=cells, coordinates=points, cell_type="triangle",
                            geometry_degree=1, comm=MPI.COMM_SELF)


@pytest.mark.parametrize("side, reverse", [(1., False), (1., True), (-1., True)])
def test_laminate_pure_bending_extension_patch_and_recovery(side, reverse):
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"),
                          mesh=_surface(reverse))
    shell = model.field(fields.shell(model.domain, interpolation="DKT"))
    K = operators.laminated_shell_operator(shell.trial, shell.test, section=_laminate(),
                                            direction=(5., 0., 1.), normal=(0., 0., side))
    F = operators.dkt_pressure(shell.test, pressure=1., normal=(0., 0., side))
    # u=e*x, w=-k*x²/2, rotation_y=k*x. Nodal interpolation is exact for
    # the membrane strain and discrete curvature on either triangle.
    e, k = .001, .01
    for x in (0., 2.):
        edge = mesh.face(model.domain, axis="x", value=x, tag=1+int(x))
        model.fix(shell.displacement, on=edge, components=(0, 1, 2),
                  value=(e*x, 0., -.5*k*x*x))
        model.fix(shell.rotation, on=edge, components=(0, 1, 2),
                  value=(0., k*x, 0.))
    result = model.step(target=shell, K=K, F=F).solve_result()
    # Integrate E(z) * (e + side*k*z) on [-.1,0] and [0,.1].
    N = 400.*e + 10.*side*k
    M = 10.*e + (4./3.)*side*k
    for name, xx in (("SF", N), ("SM", M)):
        values = result.fields[name].field.x.array.reshape(-1, 3, 3)
        np.testing.assert_allclose(values, [np.diag([xx, 0., 0.])]*2, atol=1.e-11)
    expected = 2.*(e*N + side*k*M)
    assert operators.quadratic_form(K, shell.value) == pytest.approx(expected, rel=1.e-10)


@pytest.mark.parametrize("reverse", [False, True])
def test_pressure_is_exact_for_quadratic_virtual_work(reverse):
    shell = fields.shell(_surface(reverse), interpolation="DKT")
    # Quadratic w=x²+xy+3 on [0,2]x[0,1] has integral 8/3+1+6.
    shell.displacement.interpolate(lambda x: np.vstack((0*x[0], 0*x[0], x[0]**2+x[0]*x[1]+3.)))
    shell.rotation.interpolate(lambda x: np.vstack((x[0], -2*x[0]-x[1], 0*x[0])))
    for pressure, z in ((3., -2.), (-2., -3.), (3., 1.)):
        F = operators.dkt_pressure(shell.test, pressure=pressure, outward_from=(1., .5, z))
        expected = -np.sign(z)*pressure*(8./3.+7.)
        assert operators.dual_product(F, shell.value) == pytest.approx(expected, rel=1.e-12)


def test_dkt_ambiguous_frame_and_invalid_inputs():
    d = _surface()
    shell = fields.shell(d, interpolation="DKT")
    n = (0., 0., 1.)
    for side in ({}, {"normal": n, "outward_from": n}, {"normal": (1., 0., 0.)},
                 {"outward_from": (0., 0., 0.)}, {"normal": [0., np.nan, 1.]}):
        with pytest.raises(ValueError):
            operators.dkt_pressure(shell.test, pressure=2., **side)
    with pytest.raises(ValueError, match="direction"):
        operators.laminated_shell_operator(shell.trial, shell.test, section=_laminate(),
                                            direction=n, normal=n)
    with pytest.raises(ValueError, match="finite"):
        operators.dkt_pressure(shell.test, pressure=np.inf, normal=n)
    with pytest.raises(ValueError, match="DKT"):
        operators.dkt_pressure(fields.shell(d).test, pressure=2., normal=n)


def test_catalog_keys_ignore_material_and_orientation_values(monkeypatch):
    import dolfinx
    from agentfem import forms
    from agentfem.backends._compiled_forms import expression_key
    from agentfem.operators._dkt_shell import _basis_expression
    from validation.portability import build_forms

    monkeypatch.setattr(dolfinx, "has_petsc", False)
    keys = {expression_key(*expr) if isinstance(expr, tuple) else forms._operator_signature(expr)
            for expr in build_forms.kernels("linear_shell", ("triangle",), 1)}
    shell = fields.shell(_surface(), interpolation="DKT")
    assert expression_key(*_basis_expression(shell)) in keys
    K = operators.laminated_shell_operator(shell.trial, shell.test, section=_laminate(),
                                           direction=(0., 1., 0.), outward_from=(0., 0., -1.))
    F = operators.dkt_pressure(shell.test, pressure=-42., outward_from=(0., 0., -1.))
    assert all(forms._operator_signature(op.expression) in keys for op in (K, F))
