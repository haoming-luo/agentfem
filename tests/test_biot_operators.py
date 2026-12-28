# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent one-element consolidation, constrained heating and cone return."""
import dolfinx
import numpy as np
import pytest

from agentfem import constitutive, constraints, fields, loads, mesh, operators, problems, results, studies


def mixed(d):
    return fields.mixed_unknown(d, degrees={"motion": 2, "pressure": 1}, vectors=("motion",))


def layer(*, alpha, drained, **options):
    d = mesh.rectangle((0., 0.), (1., 1.), (1, 1))
    state = mixed(d)
    study = studies.static_solid(dimension=2, assumption="plane_strain")
    # E=100, nu=.25 -> lambda=mu=40. Confined modulus 120, bulk=200/3.
    medium = operators.Biot(state, study=study, young=100., poisson=.25, coefficient=alpha,
                            biot_modulus=330., **options)
    top = mesh.face(d, axis="y", value=1.)
    base = mesh.face(d, axis="y", value=0.)
    sides = mesh.boundary(d, lambda x: np.isclose(x[0], 0.) | np.isclose(x[0], 1.), name="rollers")
    bcs = [constraints.dirichlet(state.space.sub(0), component=0, on=sides),
           constraints.dirichlet(state.space.sub(0), component=1, on=base)]
    if drained:
        bcs.append(constraints.dirichlet(state.space, component=1, on=top))
    return state, medium, bcs, loads.pressure(2., on=top)


@pytest.mark.parametrize("alpha,temperature", [(.45, 0.), (.8, 12.)])
def test_undrained_heating_and_rejected_control(alpha, temperature):
    state, medium, bcs, force = layer(
        alpha=alpha, drained=False, thermal_expansion=.0003, fluid_content_expansion=.0007)
    thermal = fields.temperature(state.space.mesh, value=temperature)
    op = medium.undrained(loads=force, temperature_change=thermal)
    problem = problems.nonlinear(op, state, constraints=bcs)
    with medium.increment():
        out = problem.solve_result()
    eps = (-2. + (200.*.0003 + alpha*330.*.0007)*temperature)/(120.+330.*alpha**2)
    p = 330.*(.0007*temperature-alpha*eps)
    np.testing.assert_allclose(out.field("pressure").x.array, p, atol=1.e-9)
    np.testing.assert_allclose(results.sample_points(out.field("motion"), [[.5, 1.]]),
                               [[0., eps]], atol=1.e-10)
    saved = state.value.x.array.copy()
    stress = medium.total_stress().values
    np.testing.assert_allclose(stress[:, 1, 1], -2., atol=1.e-9)
    with pytest.raises(RuntimeError, match="reject"):
        with medium.increment():
            thermal.value.x.array[:] += 100.
            state.value.x.array[:] = 1.
            raise RuntimeError("reject trial")
    np.testing.assert_array_equal(state.value.x.array, saved)
    np.testing.assert_allclose(medium.total_stress().values, stress, atol=1.e-11)


@pytest.mark.parametrize("mobility,theta", [(.01, .5), (.02, .85), (.03, 1.)])
def test_darcy_single_drainage_shape_exact_discrete_balance(mobility, theta):
    # q=1-y is the only independent pressure mode. Integrating q and q²
    # gives 1/2 and 1/3. The quadratic displacement can match sigma_yy=-2
    # everywhere, so pressure and displacement follow this scalar recurrence.
    alpha = .6
    state, medium, bcs, force = layer(alpha=alpha, drained=True)
    storage = (1./330. + alpha**2/120.)/3.
    expected = None
    for dt in (.03, .03, .01):
        K, F = medium.consolidation(dt=dt, mobility=mobility, theta=theta, loads=force)
        with medium.increment():
            out = problems.linear_system(K, F, unknown=state, constraints=bcs).solve_result()
        rhs = (alpha/120. if expected is None else (storage-(1.-theta)*dt*mobility)*expected)
        expected = rhs/(storage+theta*dt*mobility)
        p = results.sample_points(out.field("pressure"), [[.5, 0.], [.5, 1.]])
        np.testing.assert_allclose(p, [expected, 0.], atol=1.e-10)
        y = results.sample_points(out.field("motion"), [[.5, 1.]], component=1)
        np.testing.assert_allclose(y, [(-2.+alpha*expected/2.)/120.], atol=1.e-11)


def test_3d_isochoric_return_elastic_unloading_and_apex_rollback():
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1))
    state = mixed(domain)
    law = constitutive.IsochoricDruckerPrager(pressure_slope=.1, intercept=1., mises_factor=.5)
    study = studies.static_solid(dimension=3, nonlinear=True)
    medium = operators.Biot(state, study=study, young=100., poisson=.25, coefficient=.5,
        biot_modulus=100., initial_mean_stress=-4., initial_pressure=2., plasticity=law)
    medium.undrained()
    # Prescribed uniform simple shear at every point; zero dilatation and dp.
    with medium.increment():
        state.value.sub(0).interpolate(lambda x: np.vstack((.1*x[1], 0.*x[0], 0.*x[0])))
    expected = (1.+.1*9.)/(.5*np.sqrt(3.))
    stress = medium.total_stress().values
    np.testing.assert_allclose(stress[:, 0, 1], expected, atol=1.e-10)
    np.testing.assert_allclose(np.trace(stress, axis1=1, axis2=2), -12., atol=1.e-10)
    old = state.value.x.array.copy()
    with pytest.raises(ValueError, match="apex"):
        with medium.increment():
            state.value.sub(0).interpolate(lambda x: .25*x)
    np.testing.assert_array_equal(state.value.x.array, old)
    np.testing.assert_allclose(medium.total_stress().values, stress, atol=1.e-10)
    with medium.increment():
        state.value.sub(0).interpolate(lambda x: np.vstack((.09*x[1], 0.*x[0], 0.*x[0])))
    np.testing.assert_allclose(medium.total_stress().values[:, 0, 1], expected-.4, atol=1.e-10)


def test_invalid_biot_combinations_and_runtime(monkeypatch):
    d = mesh.rectangle((0., 0.), (1., 1.), (1, 1))
    state = mixed(d)
    params = dict(study=studies.static_solid(dimension=2, assumption="plane_strain"),
                  young=10., poisson=.2, biot_modulus=200.)
    with pytest.raises(ValueError, match="plane strain"):
        operators.Biot(state, **dict(params, study=studies.static_solid(dimension=2, assumption="plane_stress")))
    with pytest.raises(ValueError, match="Biot coefficient"):
        operators.Biot(state, **params, coefficient=1.2)
    with pytest.raises(ValueError, match="quadratic"):
        operators.Biot(fields.mixed_unknown(d, degrees={"U": 1, "P": 1}, vectors=("U",)), **params)
    with pytest.raises(ValueError, match="temperature"):
        operators.Biot(state, **params, thermal_expansion=.01).undrained()
    with pytest.raises(ValueError, match="mobility"):
        operators.Biot(state, **params).consolidation(dt=.1, mobility=-1.)
    with pytest.raises(ValueError, match="isothermal"):
        operators.Biot(state, **params, thermal_expansion=.01).consolidation(dt=1., mobility=1.)
    with pytest.raises(ValueError, match="both zero"):
        constitutive.IsochoricDruckerPrager(pressure_slope=0., intercept=0.)
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    with pytest.raises(NotImplementedError, match="PETSc"):
        operators.Biot(state, **params)


def test_axisymmetric_equal_pressure_exact_ring_patch():
    domain = mesh.rectangle((1., 0.), (3., .75), (3, 1))
    state = mixed(domain)
    study = studies.static_solid(dimension=2, assumption="axisymmetric")
    medium = operators.Biot(state, study=study, young=100., poisson=.25,
                            coefficient=.6, biot_modulus=90.)
    loads_in_out = [loads.pressure(1.5, on=mesh.face(domain, axis=0, value=x, tag=i))
                    for i, x in enumerate((1., 3.), start=1)]
    op = medium.undrained(loads=loads_in_out)
    ends = mesh.boundary(domain, lambda x: np.isclose(x[1], 0.) | np.isclose(x[1], .75))
    roller = constraints.dirichlet(state.space.sub(0), component=1, on=ends)
    with medium.increment():
        out = problems.nonlinear(op, state, constraints=[roller]).solve_result()
    # u_r = e*r, epsilon_zz = 0, sigma_rr=sigma_tt = -1.5.
    e = -1.5/(2.*(40.+40.+.6**2*90.))
    radii = np.array([1., 1.6, 3.])
    pts = np.column_stack((radii, np.zeros_like(radii)))
    np.testing.assert_allclose(results.sample_points(out.field("motion"), pts, component=0),
                               radii*e, atol=1.e-10)
    np.testing.assert_allclose(out.field("pressure").x.array, -2.*.6*90.*e, atol=1.e-10)
    np.testing.assert_allclose(medium.total_stress().values[:, (0, 1), (0, 1)], -1.5,
                               atol=1.e-10)


def test_internally_heated_fixed_3d_sealed_cube():
    d = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1))
    state = mixed(d)
    study = studies.static_solid(dimension=3)
    medium = operators.Biot(state, study=study, young=100., poisson=.25, biot_modulus=80.,
                            thermal_expansion=.001, fluid_content_expansion=.004)
    op = medium.undrained(temperature_change=fields.temperature(d, value=2.))
    bcs = [constraints.dirichlet(state.space.sub(0), component=i,
                                on=mesh.face(d, axis=i, value=v))
           for i in range(3) for v in (0., 1.)]
    with medium.increment():
        out = problems.nonlinear(op, state, constraints=bcs).solve_result()
    np.testing.assert_allclose(out.field("motion").x.array, 0., atol=1.e-11)
    np.testing.assert_allclose(out.field("pressure").x.array, .64, atol=1.e-10)
    np.testing.assert_allclose(medium.total_stress().values[:, 2, 2], -1.04, atol=1.e-10)


def test_quad_q2_tensor_recovery_and_explicit_interface_smoothing():
    d = mesh.rectangle((0., 0.), (2., 1.), (2, 1))
    q = constitutive.QuadratureField.create(d, degree=4, value_shape=(2, 2), name="quadratic")
    x, y = q.owned_physical_points.reshape(-1, 2).T
    value = 10.*(x>1.) + x*x + y*y
    q.assign(value[:, None, None]*np.eye(2))
    nodes = results.extrapolate_element_nodes(q, degree=2)
    assert nodes.owned_values.shape == (2, 9, 2, 2)
    xy = nodes.owned_coordinates
    cut = np.isclose(xy[..., 0], 1.) & np.isclose(xy[..., 1], .5)
    np.testing.assert_allclose(np.sort(nodes.owned_values[cut][:, 0, 0]), [1.25, 11.25])
    averaged = nodes.nodal_average(component=(1, 1))
    p = results.sample_points(averaged, [[.5, .5], [1., .5], [1.5, .5]])
    np.testing.assert_allclose(p, [.5, 6.25, 12.5], atol=1.e-11)
    with pytest.raises(ValueError, match="component"):
        nodes.nodal_average(component=1)
