# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""The support rate includes capacity, not just the final conduction flux."""
import numpy as np
import pytest
from mpi4py import MPI

from agentfem import amplitudes, constitutive, elements, fields, mesh, models, results, studies


def wall(*, nx=1, q8=False):
    domain = mesh.rectangle((0., 0.), (1., 1.), (nx, 4), cell_type="quadrilateral",
                            comm=MPI.COMM_WORLD)
    model = models.create(study=studies.transient_heat_transfer(dimension=2), mesh=domain)
    T = model.field(fields.temperature(domain, value=300.,
                    element=elements.quad8_scalar_element() if q8 else None))
    model.material(constitutive.thermoelastic(
        young=1.e9, poisson=.3, thermal_expansion=0., density=2.,
        specific_heat=3., conductivity=5., reference_temperature=300.))
    left = model.prescribed_temperature(T, 300., on=mesh.face(domain, axis="x", value=0.))
    right = model.prescribed_temperature(T, amplitudes.tabular([0., 1.], [300., 302.]),
                                        on=mesh.face(domain, axis="x", value=1.))
    return model, T, left, right


def run(model, T, left, right):
    step = model.step(target=T, dt=.5, steps=2, progress=False)
    return step.solve_result(history=[results.heat_reaction_history("cold", on=left),
                                      results.heat_reaction_history("hot", on=right)])


@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="two different boundary choices")
def test_same_channel_cannot_sum_different_physical_supports_across_ranks():
    model, T, left, right = wall()
    step = model.step(target=T, dt=.5, steps=2, progress=False)
    for choice in (right, wall()[3]):
        mixed = results.heat_reaction_history("q", on=left if MPI.COMM_WORLD.rank == 0 else choice)
        with pytest.raises(RuntimeError, match="Temperature support index differs"):
            step.solve_result(history=[mixed])
        assert step.completed_steps == 0 and not step.history_records
    cold = results.heat_reaction_history("q", on=left)
    rates = step.solve_result(history=[cold]).histories["q"]
    np.testing.assert_allclose(rates.values, [0., -3., -8.], atol=1.e-10)


def test_face_rates_from_consistent_mass_and_flux():
    result = run(*wall())
    # One Q1 along x: C/dt times the ramp contributes 2 and 4 on opposite ends.
    np.testing.assert_allclose(result.histories["cold"].values, [0., 2-5, 2-10], atol=1.e-10)
    np.testing.assert_allclose(result.histories["hot"].values, [0., 4+5, 4+10], atol=1.e-10)


def test_q8_storage_and_rate_balance():
    model, T, left, right = wall(nx=3, q8=True)
    assert T.space.dofmap.index_map.size_global == 20 + 15 + 16  # vertices + edge midpoints
    result = run(model, T, left, right)
    curves = result.histories
    rate = np.diff(curves["thermal_content"].values)/.5
    power = np.array(curves["cold"].values) + curves["hot"].values
    np.testing.assert_allclose(rate, power[1:], rtol=0., atol=1.e-10)
    with pytest.raises(ValueError, match="scalar"):
        fields.temperature(model.domain, element=elements.quad8_displacement_element())
    with pytest.raises(ValueError, match="degree"):
        fields.temperature(model.domain, element=elements.quad8_scalar_element(), degree=2)


def test_reject_foreign_and_overlapping_temperature_supports():
    model, T, left, right = wall(nx=2)
    foreign = wall(nx=2)[2]
    with pytest.raises(ValueError, match="active"):
        run(model, T, foreign, right)
    model.prescribed_temperature(T, 300., on=mesh.face(model.domain, axis="x", value=0.))
    with pytest.raises(ValueError, match="overlap"):
        run(model, T, left, right)


@pytest.mark.skipif(MPI.COMM_WORLD.size != 1, reason="serial temporary checkpoint")
@pytest.mark.parametrize("portable", [False, True])
def test_restart_binds_the_measured_dofs_not_just_the_label(tmp_path, portable):
    def channel(on, unit="W"):
        return results.heat_reaction_history("q", on=on, unit=unit)

    model, T, left, _ = wall()
    step = model.step(target=T, dt=.5, steps=2, progress=False)
    step.run(until_step=1, history=[channel(left)])
    saved = step.save_checkpoint(tmp_path / "left", portable=portable)

    model, T, left, right = wall()
    step = model.step(target=T, dt=.5, steps=2, progress=False)
    step.load_checkpoint(saved)
    copied = step.save_checkpoint(tmp_path / "copy", portable=portable)
    step = model.step(target=T, dt=.5, steps=2, progress=False)
    step.load_checkpoint(copied)
    for invalid in ([channel(right)], [channel(left, "kW")], []):
        with pytest.raises(RuntimeError, match="checkpoint.*history.*q"):
            step.solve_result(history=invalid)
        assert step.completed_steps == 1 and len(step.history_records) == 2
    recovered = step.solve_result(history=[channel(left)])
    np.testing.assert_allclose(recovered.histories["q"].values, [0., -3., -8.], atol=1.e-10)


@pytest.mark.skipif(MPI.COMM_WORLD.size != 1, reason="serial temporary checkpoint")
def test_heat_reaction_restart_keeps_last_increment(tmp_path):
    def configured():
        model, T, _, right = wall(nx=3, q8=True)
        step = model.step(target=T, dt=.5, steps=2, progress=False)
        return step, [results.heat_reaction_history("hot", on=right)]

    partial, history = configured()
    partial.run(until_step=1, history=history)
    saved = partial.save_checkpoint(tmp_path / "heated")
    restarted, history = configured()
    restarted.load_checkpoint(saved)
    result = restarted.solve_result(history=history)
    reference = run(*wall(nx=3, q8=True))
    np.testing.assert_allclose(result.histories["hot"].values, reference.histories["hot"].values,
                               rtol=0., atol=1.e-10)
