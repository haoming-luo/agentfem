# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Checks through model.step, with thermal and mechanical references."""
import numpy as np
import pytest
from mpi4py import MPI
from agentfem import constitutive as c, fields, mesh, models, studies, steps, results
from test_small_strain_temperature import ThermalMaterial


def block(parallel=False):
    return mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 2, 1) if parallel else (2, 1, 1),
                       cell_type="hexahedron", comm=MPI.COMM_SELF)


def conduction(domain):
    heat = models.create(study=studies.steady_heat_transfer(dimension=3), mesh=domain)
    temp = heat.field(fields.temperature(domain, value=300.))
    heat.material(c.thermoelastic(young=100., poisson=.3, density=1., thermal_expansion=0.,
                                 conductivity=1., specific_heat=1., reference_temperature=300.))
    for x in (0., 1.):
        heat.prescribed_temperature(temp, on=mesh.face(domain, axis="x", value=x), value=300.+50*x)
    heat.step(target=temp).solve()
    return temp


def thermal_step(solved=False, offset=0.):
    domain = block()
    source = conduction(domain) if solved else lambda X, t: 300.+offset+50*X[:, 0]
    temp = fields.prescribed(source, name="TEMP", times=(0., .7, 2.), unit="K", time_unit="s")
    solid = models.create(study=studies.static_solid(dimension=3, nonlinear=True), mesh=domain)
    u = solid.field(fields.displacement(domain))
    solid.material(ThermalMaterial())
    for i, axis in enumerate("xyz"):
        solid.fix(u, on=mesh.face(domain, axis=axis, value=0.), component=i)
    return solid.step(target=u, duration=2., time_unit="s", temperature=temp,
                      material_points=(results.material_point("probe", cell=0),),
                      incrementation=steps.fixed(4), progress=False)


def test_conduction_matches_prescription_at_each_point_and_after_restart(tmp_path):
    full = thermal_step()
    result = full.solve_result()
    spatial = result.fields["TEMP"].sampling
    np.testing.assert_allclose(spatial.values, 300+50*full._temperature_input.coordinates[:, 0])
    np.testing.assert_allclose(sorted(result.fields["TEMP_CELL"].field.x.array), [312.5, 337.5])
    assert next(h for h in full.material_point_histories if h.name == "probe.TEMP").latest == spatial.values[0]
    partial = thermal_step(True)
    partial.solve(until=.5)
    checkpoint = partial.save_checkpoint(tmp_path / "heat")
    resumed = thermal_step(True)
    resumed.load_checkpoint(checkpoint)
    resumed.solve()
    np.testing.assert_allclose(resumed.solution.x.array, full.solution.x.array, atol=1.e-11)
    np.testing.assert_allclose(resumed.reaction_field().x.array, full.reaction_field().x.array, atol=1.e-10)
    for name, values in full.state.snapshot().items():
        np.testing.assert_allclose(resumed.state.snapshot()[name], values, atol=1.e-10)
    with pytest.raises(ValueError):
        thermal_step(offset=1.).load_checkpoint(checkpoint)


def regional(*, parallel=False, reverse=False, missing=False, overlap=False,
             mixed=False, limit=np.inf, damage=False, planar=False):
    from dataclasses import replace
    from test_history_material_temperature import ThermalHistory

    class Exposure(ThermalHistory):
        def summary(self):
            return {**super().summary(), "alpha": self.alpha}

    class Memory(Exposure):
        state_schema = c.MaterialStateSchema("memory", (
            c.MaterialStateVariable("MEM", shape=(1, 2), initial_value=[[3., 4.]]),))

        def update(self, point):
            assert point.state_schema == self.state_schema
            value = super().update(point)
            return replace(value, state_new=point.state_old + point.time_increment)

    if planar:
        domain = mesh.rectangle((0., 0.), (1., 1.), (2, 1),
                                cell_type="quadrilateral", comm=MPI.COMM_SELF)
        study = studies.static_solid(dimension=2, assumption="plane_strain", nonlinear=True)
    else:
        domain = block(parallel)
        study = studies.static_solid(dimension=3, nonlinear=True)
    model = models.create(study=study, mesh=domain)
    u = model.field(fields.displacement(domain))
    axis_index = int(parallel)
    zones = mesh.partition_cells(domain, left=lambda X: X[axis_index] <= .5, right=lambda X: X[axis_index] > .5)
    left, right = (zones.right, zones.left) if reverse else (zones.left, zones.right)
    first = Exposure(limit)
    second = Memory() if mixed else Exposure()
    second.alpha = 2*first.alpha
    if damage:
        from examples.history_material.material import HistoryMaterial
        second = HistoryMaterial(mechanism="damage", thermal_expansion=2*first.alpha)
    model.material(first, region=left)
    if not missing:
        model.material(second, region=left if overlap else right)
    for i, axis in enumerate("xy" if planar else "xyz"):
        for x in (0., 1.):
            model.fix(u, on=mesh.face(domain, axis=axis, value=x), component=i)
    return model.step(target=u, duration=2., time_unit="s", temperature=350.,
                      incrementation=(steps.automatic(initial=.5, minimum=.005, maximum=.5)
                                      if np.isfinite(limit) else steps.fixed(4)), progress=False)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
def test_regional_stress_and_history_restart(tmp_path, mixed, parallel):
    step = regional(parallel=parallel, mixed=mixed)
    step.solve()
    ids = np.repeat(step.material.cell_regions, len(step.state.reference_field.points))
    # Both ends fixed, interface free. Solve continuity of nominal traction
    # with stretches 1+d and 1-d independently of the element implementation.
    from scipy.optimize import brentq

    def nominal(stretch, region):
        return stretch * (100*(stretch**2 - 1) - 2.*region)

    d = brentq(lambda v: nominal(1+v, 1)-nominal(1-v, 2), -.05, .05)
    stretches = np.where(ids == 1, 1+d, 1-d)
    np.testing.assert_allclose(step.response.cauchy_stress.values[:, int(parallel), int(parallel)], nominal(1+d, 1), atol=1e-8)
    lateral = (50*(stretches**2-1)-2.*ids)/stretches
    np.testing.assert_allclose(step.response.cauchy_stress.values[:, 2, 2], lateral, atol=1e-8)
    state = step.state.snapshot()
    if mixed:
        np.testing.assert_allclose(state["R1_EXPOSURE"], np.where(ids == 1, 700., 0.))
        np.testing.assert_allclose(state["R2_MEM"][:, 0, 0], np.where(ids == 2, 5., 3.))
    partial = regional(parallel=parallel, mixed=mixed)
    partial.solve(until=.5)
    path = partial.save_checkpoint(tmp_path / "half")
    restored = regional(parallel=parallel, mixed=mixed)
    restored.load_checkpoint(path)
    restored.solve()
    for name, values in state.items():
        np.testing.assert_allclose(restored.state.snapshot()[name], values)
    with pytest.raises(ValueError, match="identity"):
        regional(parallel=parallel, mixed=mixed, reverse=True).load_checkpoint(path)


@pytest.mark.parametrize("flag", ["missing", "overlap"])
def test_reject_incomplete_or_ambiguous_history_regions(flag):
    with pytest.raises(ValueError, match="cover|overlap"):
        regional(**{flag: True})


def test_failed_second_region_restores_both_histories(monkeypatch):
    step = regional(mixed=True)
    step.solve(until=.5)
    before = step._snapshot()
    second = step.material.materials[2].provider
    original = second.update

    def fail(point):
        original(point)
        raise RuntimeError("second material failed")

    monkeypatch.setattr(second, "update", fail)
    with pytest.raises(RuntimeError):
        step.solve()
    assert step.accepted_load_factor == .5
    np.testing.assert_array_equal(step.solution.x.array, before["U"])
    for name, values in step.state.snapshot().items():
        np.testing.assert_array_equal(values, before["state"][name])
    for name, field in step._responses.items():
        np.testing.assert_array_equal(field.x.array, before["response"][name])


@pytest.mark.parametrize("clamped", [True, False], ids=["parallel", "bimetal"])
def test_bonded_equal_layers(clamped):
    """Equal E, equal thickness, nu=0. Resolve the midspan away from end effects."""
    from agentfem import eigenstrains

    length, h = 20., 1.
    domain = mesh.rectangle((0., 0.), (length, h), (80, 8), comm=MPI.COMM_SELF,
                            cell_type="quadrilateral")
    regions = mesh.partition_cells(domain, lower=mesh.layer("y", upper=h/2),
                                   upper=mesh.layer("y", lower=h/2))
    model = models.create(study=studies.static_solid(dimension=2, assumption="plane_strain"), mesh=domain)
    u = model.field(fields.displacement(domain, degree=2))
    for region, alpha in ((regions.lower, 1e-5), (regions.upper, 2e-5)):
        model.material(c.thermoelastic(young=1e6, poisson=0., density=1., thermal_expansion=alpha,
                                      conductivity=1., specific_heat=1., reference_temperature=300.),
                       region=region)
    model.eigenstrain(eigenstrains.thermal(fields.temperature(domain, value=400.)))
    if clamped:
        # End rollers constrain x only so that the transverse thermal strain is free.
        for end in (0., length):
            model.fix(u, on=mesh.face(domain, axis="x", value=end), component=0)
        model.fix(u, on=mesh.face(domain, axis="y", value=0.), component=1)
    else:
        model.fix(u, on=mesh.face(domain, axis="x", value=0.))
    result = model.step(target=u).solve_result()
    if clamped:
        stress = result.fields["S"].field.x.array.reshape(-1, 2, 2)[:, 0, 0]
        np.testing.assert_allclose(np.sort(stress), np.repeat([-2000., -1000.], len(stress)//2), rtol=1e-8)
    else:
        x, y = u.space.tabulate_dof_coordinates()[:, :2].T
        mid = np.isclose(y, h/2) & (x >= length/4) & (x <= 3*length/4)
        deflection = u.value.x.array.reshape(-1, 2)[mid, 1]
        curvature = 2*np.polyfit(x[mid], deflection, 2)[0]
        # Force and moment equilibrium give kappa = -3*(eps_top-eps_bottom)/(2*h).
        np.testing.assert_allclose(curvature, -1.5e-3/h, rtol=1e-3)


def test_damage_bonded_to_thermal_elasticity_with_cutback_and_restart(tmp_path):
    full = regional(damage=True)
    full.solve()
    partial = regional(damage=True, limit=.21)
    partial.solve(until=.5)
    assert any(not r["accepted"] for r in partial.attempted_increments)
    resumed = regional(damage=True, limit=.21)
    resumed.load_checkpoint(partial.save_checkpoint(tmp_path/"damage"))
    resumed.solve()
    ids = np.repeat(full.material.cell_regions, len(full.state.reference_field.points))
    history = resumed.state.snapshot()
    np.testing.assert_allclose(history["R1_EXPOSURE"], np.where(ids == 1, 700., 0.))
    np.testing.assert_allclose(history["R2_AGE"], np.where(ids == 2, 2., 0.))
    assert np.all(history["R2_KAPPA"][ids == 2] > 0.)
    np.testing.assert_array_equal(history["R2_KAPPA"][ids == 1], 0.)
    for key, values in full.state.snapshot().items():
        np.testing.assert_allclose(history[key], values, atol=1e-9)
    np.testing.assert_allclose(resumed.solution.x.array, full.solution.x.array, atol=1e-9)


def test_two_region_plane_strain_matches_thickness_constrained_solid():
    plane = regional(mixed=True, planar=True)
    solid = regional(mixed=True)
    for step in (plane, solid):
        step.solve()
    for region in (1, 2):
        stresses = []
        for step in (plane, solid):
            selected = np.repeat(step.material.cell_regions, len(step.state.reference_field.points)) == region
            stresses.append(step.response.cauchy_stress.values[selected].mean(axis=0))
        np.testing.assert_allclose(*stresses, atol=1e-9)
