# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Build reusable surface and isoparametric solid forms, without case inputs."""
from dolfinx import fem
import numpy as np
import ufl

from agentfem import constitutive, eigenstrains, fields, forms, mesh, operators, studies
from agentfem.constitutive import elasticity
from agentfem.operators.elasticity import eigenstrain_vector
from agentfem.operators._linear_shell import _shell_expressions
from agentfem.results._thin_structure import _SHELL_POINTS
from agentfem.results.projection import _projection_forms, _small_strain_expressions


def projections(domain, expressions, *, family="DG", degree=0):
    for name, expr in expressions.items():
        lhs, rhs, _ = _projection_forms(
            [(expr, ufl.dx(domain=domain))], domain=domain, family=family,
            degree=degree, name=name)
        yield lhs
        yield rhs


def surface_domain(cell):
    if cell == "triangle":
        return mesh.rectangular_surface((0., 0., 0.), (1., 1., 0.), (1, 1), diagonal="10-01")
    if cell != "quadrilateral":
        raise ValueError(f"Unsupported surface cell: {cell}")
    return mesh.mapped_grid(
        axes=(np.arange(2.),) * 2, cell_type="quadrilateral",
        mapping=lambda xy: np.vstack((xy, np.zeros_like(xy[0]))))


def thermal_shell_forms(domain, degree):
    """Unmarked midsurface forms. The native binder does not support tagged dx."""
    from agentfem import materials
    T = fields.mixed_scalar_unknown(domain, degrees=dict.fromkeys(("lo", "mid", "hi"), degree))
    shell = operators.ThermalShell(T, thickness=1., conductivity=(1., 1., 1.),
                                   frame=materials.MaterialFrame("axes", np.eye(3)))
    yield shell.conduction().expression
    yield shell.source(1.).expression
    yield shell.source(fields.scalar_unknown(domain, degree=degree).value).expression
    for side in ("top", "bottom"):
        yield shell.flux(1., face=side).expression
        for op in shell.convection(face=side, coefficient=1., ambient_temperature=1.):
            yield op.expression


def surface_forms(domain, degree):
    if domain.ufl_cell().cellname == "triangle":
        from agentfem.operators._dkt_shell import _basis_expression
        yield _basis_expression(fields.shell(domain, interpolation="DKT"))
        yield from _elastic_surface(domain, "DKT")
    else:
        yield from _elastic_surface(domain, None)
        yield from _elastic_surface(domain, "Q8")
    yield from _laminate_surface(domain)


def _laminate_surface(domain):
    from agentfem import materials

    quad = domain.ufl_cell().cellname == "quadrilateral"
    shell = fields.shell(domain, interpolation=None if quad else "DKT")
    mat = constitutive.orthotropic_plane_stress_2d(ex=3., ey=1., nuxy=.2, gxy=.5, density=1.)
    layup = materials.laminate([materials.ply(mat, .1, angle=a, name=str(a), transverse_shear=(.4, .6)) for a in (-35., 35.)])
    for mode in ("normal", "spin"):
        op = operators.laminated_shell_operator(shell.trial, shell.test, section=layup,
                                               direction=(1., 0., 0.), normal=(0., 0., 1.),
                                               drilling=mode)
        yield op.expression
        yield operators.shell_drilling_operator(op).expression
    yield operators.shell_pressure(shell.test, pressure=1., normal=(0., 0., 1.)).expression
    yield operators.stress_work_vector(ufl.split(shell.test)[0], np.eye(3)).expression
    expressions, _ = _shell_expressions(shell.value, op.metadata)
    yield from projections(domain, expressions)


def _elastic_surface(domain, interpolation):
    field = fields.shell(domain, interpolation=interpolation)
    op = operators.linear_shell_operator(field.trial, field.test, young=1., poisson=.25,
                                         thickness=1.)
    yield op.expression
    inertias = ("director", "isotropic") + (("hermite",) if interpolation=="DKT" else ())
    for inertia in (() if interpolation == "Q8" else inertias):
        yield operators.linear_shell_mass_operator(
            field.trial, field.test, density=1., thickness=.1, inertia=inertia).expression
    yield operators.shell_geometric_stiffness(op, field).expression
    for side in (dict(normal=(0.,0.,1.)), dict(outward_from=(0.,0.,-1.))):
        pressure = operators.shell_pressure(field.test, pressure=1., **side)
        yield pressure.expression
        yield operators.shell_geometric_stiffness(
            op, field, follower_pressure=pressure).expression
    load = fem.Constant(domain, np.ones(3))
    for v in ufl.split(field.test):
        yield forms.boundary_flux_virtual_work(load, v, ufl.ds(1))
    expressions, t = _shell_expressions(field.value, op.metadata)
    if interpolation != "DKT":
        for name, xi in _SHELL_POINTS.items():
            expressions[name] = expressions["SF"]/t + 6*xi*expressions["SM"]/t**2
    yield from projections(domain, expressions)


def section_forms(domain, degree, *, equilibrium):
    import basix
    from agentfem.operators._plastic_shell import _flat_kinematics, _localize, _section_gradient
    from agentfem.kernel._local_gradient import LocalTranslation
    state = fields.shell(domain).value
    if equilibrium:
        yield from shell_equilibrium_forms(state)
        return
    _, _, _, mid, slope = _flat_kinematics(state)
    gradient = _section_gradient(mid, slope)
    points, _ = basix.make_quadrature(domain.basix_cell(), degree)
    yield gradient, points
    yield _localize(state, LocalTranslation(state).field, gradient), points
    yield ufl.SpatialCoordinate(domain), points
    yield ufl.JacobianDeterminant(domain), points
def shell_equilibrium_forms(state):
    from agentfem.constitutive.finite_strain_plasticity import FiniteStrainJ2Logarithmic
    from agentfem.operators._plastic_shell import PlasticShellAssembly
    from agentfem.operators._spatial_shell import _FaceForms
    from agentfem.operators._coupled_shell_tool import _coupling_forms
    from agentfem.interactions import ForceControlledTranslation

    space = state.function_space
    domain = space.mesh
    test, trial = ufl.TestFunction(space), ufl.TrialFunction(space)
    law = FiniteStrainJ2Logarithmic(young=1000., poisson=.25, yield_stress=10., hardening_modulus=50.)
    for local in (False, True):
        shell = PlasticShellAssembly(state, law, thickness=.1, local_gradients=local)
        for expr in (shell.residual, shell.jacobian):
            for integral in expr.integrals():
                yield ufl.Form([integral])
    load = fem.Constant(domain, np.ones(3))
    factor = fem.Constant(domain, 1.)
    for component in ufl.split(test):
        yield -(factor * forms.boundary_flux_virtual_work(load, component, ufl.ds(1)))
    yield -(factor * forms.body_load_form(load, ufl.split(test)[0]))
    for mode in ("fixed_nominal", "isochoric"):
        face = _FaceForms(shell, test, .05, mode)
        yield ufl.JacobianDeterminant(domain), face.anchor.points
        yield ufl.SpatialCoordinate(domain), face.anchor.points
        yield face.face, face.anchor.points
        yield -face.work
        yield -ufl.derivative(face.work, state, trial)
        ctrl = ForceControlledTranslation((0., 0., -1.), 1., (0., 1.), .1, 1.e-8)
        axis = fem.Constant(domain, np.asarray(ctrl.direction, dtype=np.float64))
        yield ufl.dot(axis, face.force.function) * face.measure
        tool = _FaceForms(shell, test, .05, mode, ctrl)
        yield -tool.work
        yield -ufl.derivative(tool.work, state, trial)
        yield from _coupling_forms(state, tool.work, tool.travel, tool.reaction)
    yield from profile_forms(shell)


def profile_forms(shell):
    """XZ midsurface fillets: pose, axes, dimensions, pressure and slip law stay live."""
    from agentfem import boundary_models as bm
    from agentfem.boundary_models._profile_contact import ShellProfileContact
    from agentfem.constitutive.quadrature import QuadratureField
    from agentfem.operators._coupled_shell_tool import _coupling_forms
    from agentfem.operators._profile_forms import profile_fields

    state = shell.state
    space = state.function_space
    domain = space.mesh
    test, trial = ufl.TestFunction(space), ufl.TrialFunction(space)
    face = shell.face_position(signed_offset=0.)
    measure = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 4})
    variation = ufl.derivative(face, state, test)
    previous = state.copy()
    old_face = ufl.replace(face, {state: previous})
    friction = bm.penalty_coulomb_friction_law(coefficient=.1, tangential_penalty=10.)
    history = QuadratureField.create(domain, name="shear", degree=4, value_shape=())
    frozen = QuadratureField.create(domain, name="traction", degree=4, value_shape=(3,))
    yield face, history.points
    release = fem.Constant(domain, 1.) * (ufl.dot(frozen.function, variation) * measure)
    yield -release
    yield -ufl.derivative(release, state, trial)
    for stop in (None, 3.):
        tool = bm.RoundedCorner((1., 2.), ((1., 0.), (0., 1.)), 1., backstop=stop)
        boundary = ShellProfileContact.from_profile(
            tool, axes=(0, 2), signed_offset=0., friction=friction,
            law=bm.ExponentialPressureOverclosure(clearance=.25, pressure_at_touch=2.))
        travel = fem.Constant(domain, 0.)
        old_motion = fem.Constant(domain, np.zeros(2))
        frame, pressure, traction, shear, axis = profile_fields(
            boundary, face, travel, (0., -1.), old_face, old_motion, history.function)
        yield shear, history.points
        accepted = pressure * frame.normal - history.function * frame.tangent
        yield accepted, history.points
        initial = ufl.replace(accepted, {state: previous, travel: fem.Constant(domain, 0.)})
        for i in boundary.axes:
            yield traction[i] * measure
            yield initial[i] * measure
        work = ufl.dot(traction, variation) * measure
        yield -work
        yield -ufl.derivative(work, state, trial)
        reaction = (axis[0] * traction[0] + axis[1] * traction[2]) * measure
        yield from _coupling_forms(state, work, travel, reaction)


def curved_domain():
    return mesh.mapped_grid(axes=(np.linspace(0., 1., 3),)*3, cell_type="hexahedron",
                            geometry_degree=2, mapping=lambda x: x)


def thermal_forms(domain, degree):
    study = studies.static_solid(dimension=3)
    u = fields.displacement(domain, degree=degree)
    temperature = fields.temperature(domain, degree=degree)
    mat = constitutive.thermoelastic(young=1., poisson=.25, density=1.,
        thermal_expansion=1., conductivity=1., specific_heat=1., reference_temperature=1.)
    source = eigenstrains.thermal(temperature)
    yield eigenstrain_vector(u, source, mat, study=study).expression
    yield from projections(domain, _small_strain_expressions(
        u.value, mat, study=study, eigenstrains=(source,)))
    import basix
    stress = elasticity.stress(u.value, mat, study=study)
    sigma = stress - elasticity.thermal_expansion_stress(temperature, mat, study=study)
    points, _ = basix.make_quadrature(domain.basix_cell(), 6)
    for expression in (ufl.SpatialCoordinate(domain), ufl.JacobianDeterminant(domain),
                       temperature.value, sigma):
        yield expression, points
    yield from projections(domain, {f"S{i}{j}": stress[i, j] for i, j in np.ndindex((3, 3))
                                    if i <= j}, family="Lagrange", degree=1)
