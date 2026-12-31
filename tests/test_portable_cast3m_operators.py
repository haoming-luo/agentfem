# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise serial structural operators with all runtime JIT forbidden."""

import dolfinx
from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
import pytest
import ufl

from agentfem import dynamics, fields, fracture, models, operators, studies
from agentfem.backends import _compiled_forms as pack, _form_builder
from agentfem.results._thin_structure import beam_vectors, line_vectors
from validation.portability import structural_forms


def _serial_only(monkeypatch, items=()):
    """Build only the control kernels, then require an exact key at runtime."""
    kernels = {}
    for item in items:
        key = pack.expression_key(*item) if isinstance(item, tuple) else item.signature()
        module, (name,) = _form_builder._compile({key: item}, dolfinx.jit.get_options())
        kernels[key] = module, getattr(module.lib, name)

    def load(key):
        if key not in kernels:
            raise pack.UnsupportedForm(f"Unexpected kernel {key}")
        return kernels[key]

    monkeypatch.setattr(pack, "_load", load)
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    monkeypatch.setattr(dolfinx.jit, "ffcx_jit", lambda *a, **kw: pytest.fail("runtime JIT"))


def test_nodal_brick_on_another_basix_build(monkeypatch):
    """Require full work equivalence, not just an accepted element ID."""
    from agentfem import elements
    from agentfem.backends import _serial_linear as serial
    from validation.portability.build_forms import hex20_elasticity_forms

    grid = mesh.create_unit_cube(MPI.COMM_SELF, 2, 1, 1, cell_type=mesh.CellType.hexahedron)
    grid.geometry.x[:, 0] += .15*grid.geometry.x[:, 1]*grid.geometry.x[:, 2]
    K, M, Km, Mm = hex20_elasticity_forms(grid, 2)
    reference = [fem.assemble_matrix(fem.form(t)).to_dense() for t in (K, M)]
    _serial_only(monkeypatch, (Km, Mm))

    def bind(form, space):
        if space.ufl_element() == elements.hex20_displacement_element():
            raise pack.ElementMismatch("Simulated consumer-side change of Basix ID")
        return pack.bind(form, space)

    monkeypatch.setattr(serial, "bind", bind)
    for form, expected in zip((K, M), reference, strict=True):
        actual = serial.assembled_matrix(form).toarray()
        np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-13)
    # No catch-all: a corrupt binary and a field-dependent form must fail.
    V = K.arguments()[0].ufl_function_space()
    unsupported = ufl.inner(fem.Function(V), ufl.TestFunction(V))*ufl.dx
    with pytest.raises(pack.ElementMismatch):
        serial.assembled_load(unsupported)

    def invalid(*args):
        raise RuntimeError("corrupt binary")
    monkeypatch.setattr(serial, "bind", invalid)
    with pytest.raises(RuntimeError, match="corrupt binary"):
        serial.assembled_matrix(K)


def test_marked_volume_integrals_bind_selected_cells_not_the_entire_mesh(monkeypatch):
    from agentfem.backends._serial_linear import assembled_load, assembled_matrix

    domain = mesh.create_unit_interval(MPI.COMM_SELF, 4)
    space = fem.functionspace(domain, ("P", 1))
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    c = fem.Constant(domain, 2.)

    def part(marker, predicate):
        cells = np.sort(mesh.locate_entities(domain, 1, predicate))
        tags = mesh.meshtags(domain, 1, cells, marker)
        return ufl.Measure("dx", domain=domain, subdomain_data=tags)(marker)

    left = part(9, lambda x: x[0] <= .75)
    right = part(9, lambda x: x[0] >= .5)
    active = part(23, lambda x: x[0] >= .5)
    load = c*v*left + v*right
    mass = c*u*v*active
    total = c*left
    # Independent nodal values from h/2 and h/6 [[2,1],[1,2]].
    order = np.argsort(space.tabulate_dof_coordinates()[:, 0])
    terms = [ufl.Form([i]) for expr in (load, mass, total) for i in expr.integrals()]
    _serial_only(monkeypatch, [pack.signature(term)[0] for term in terms])
    np.testing.assert_allclose(assembled_load(load)[order], np.array([2, 4, 5, 4, 1])/8)
    matrix = assembled_matrix(mass).toarray()[np.ix_(order, order)]
    reference = np.zeros((5, 5))
    reference[2:, 2:] = np.array([[2, 1, 0], [1, 4, 1], [0, 1, 2]])/12
    np.testing.assert_allclose(matrix, reference, atol=1.e-15, rtol=0)
    bound = pack.compile_integral(total, space)
    assert fem.assemble_scalar(bound) == pytest.approx(1.5)
    c.value = 4.
    assert fem.assemble_scalar(bound) == pytest.approx(3.)


def test_dense_search_extracts_only_free_dofs_from_serial_csr(monkeypatch):
    domain = mesh.create_unit_interval(MPI.COMM_SELF, 2)
    model = models.create(study=studies.modal_solid(dimension=1), mesh=domain)
    u = model.field(fields.scalar_unknown(domain, degree=1, name="u"))
    K = operators.from_ufl(u.trial.dx(0)*u.test.dx(0)*ufl.dx, name="K")
    M = operators.from_ufl(u.trial*u.test*ufl.dx, name="M")
    ends = fem.locate_dofs_geometrical(u.space, lambda x: ~np.isclose(x[0], .5))
    bc = fem.dirichletbc(0., ends, u.space)
    step = model.step(target=u, K=K, M=M, modes=1, constraints=[bc])
    _serial_only(monkeypatch, (K.expression, M.expression))
    modes = dynamics.search_modes(step, method="interval", frequencies_hz=(0., 1.))
    # Two half-length P1 elements: center stiffness 4, consistent mass 1/3.
    assert modes.eigenvalues[0] == pytest.approx(12.)
    assert not modes.modes[ends].any()
    assert modes.residual_norms[0] < 1.e-12


@pytest.mark.parametrize("components", [3, 6])
@pytest.mark.parametrize("degree", [1, 2])
def test_line_components_need_no_generated_code(monkeypatch, components, degree):
    domain = mesh.create_unit_interval(MPI.COMM_SELF, 3)
    state = fem.Function(fem.functionspace(domain, ("P", degree, (components,))))
    state.interpolate(lambda x: np.arange(1, components+1)[:, None] + x[0]**degree)
    _serial_only(monkeypatch)
    u, r = (beam_vectors if components == 6 else line_vectors)(state)
    x = u.function_space.tabulate_dof_coordinates()[:, 0]
    values = x[:, None]**degree + np.arange(1, components+1)
    if components == 3:
        values = np.column_stack((values[:, :2], np.zeros((len(x), 3)), values[:, 2]))
    np.testing.assert_allclose(u.x.array.reshape(-1, 3), values[:, :3])
    np.testing.assert_allclose(r.x.array.reshape(-1, 3), values[:, 3:])


def test_dkt_basis_and_edge_load_use_installed_surface_kernels(monkeypatch):
    from test_dkt_shell_step import sheet, step

    d = structural_forms.surface_domain("triangle")
    items = [item for item in structural_forms.surface_forms(d, 1)
             if isinstance(item, tuple) or item.integrals()[0].integral_type() == "exterior_facet"]
    _serial_only(monkeypatch, items)
    model, shell, edge = sheet(thickness=.2, young=1200., cells=(2, 2))
    model.traction((.6, 0., 0.), on=edge)
    step(model, shell).solve()
    u = shell.displacement.collapse()
    x = u.function_space.tabulate_dof_coordinates()[:, 0]
    np.testing.assert_allclose(u.x.array[::3], .6*x/(1200.*.2), atol=1.e-11)


def test_two_argument_expression_rejected_before_kernel_load(monkeypatch):
    d = mesh.create_unit_interval(MPI.COMM_SELF, 1)
    v = fem.functionspace(d, ("P", 1))
    _serial_only(monkeypatch)
    with pytest.raises(pack.UnsupportedForm, match="at most one argument"):
        pack.InstalledExpression(ufl.TrialFunction(v)*ufl.TestFunction(v), np.array([[.5]]))


def test_unavailable_tip_sampling_stops_before_recovery(monkeypatch):
    from test_discrete_tip import disk

    d = disk()
    u = fem.Function(fem.functionspace(d, ("P", 2, (2,))))
    tip = fracture.crack_set(fracture.segment("a", start=(-1., 0.), end=(0., 0.))).tip("a:end")
    mat = fracture.linear_elastic_fracture_material(
        young_modulus=1800., poisson_ratio=.23, assumption="plane_stress")
    _serial_only(monkeypatch)
    with pytest.raises(pack.UnsupportedForm, match="Missing cell expression on triangle"):
        fracture.discrete_tip_integrals(displacement=u, material=mat, tip=tip, layers=6)
