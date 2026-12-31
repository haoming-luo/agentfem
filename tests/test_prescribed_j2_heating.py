# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Prescribed J2 heating: free expansion, constraint and restarts."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import constitutive, eigenstrains, fields, mesh, models, results, solvers, steps, studies


def _bar(*, restrained=True, field=True, target=800., assumption="axisymmetric", nsteps=2):
    g = mesh.rectangle((0., 0.), (1., 2.), (2, 2),
                       cell_type="quadrilateral", comm=MPI.COMM_SELF)
    m = models.create(study=studies.static_solid(
        dimension=2, assumption=assumption, nonlinear=True), mesh=g)
    u = m.field(fields.displacement(g))
    m.material(constitutive.chaboche(young=200000., poisson=.3, yield_stress=300.,
                                    backstresses=[(2000., 0.)]))
    m.fix(u, on=mesh.face(g, axis="x", value=0.), component=0)
    m.fix(u, on=mesh.face(g, axis="y", value=0.), component=1)
    if restrained:
        m.fix(u, on=mesh.face(g, axis="y", value=2.), component=1)
    T = fields.temperature(g, value=target) if field else target
    m.eigenstrain(eigenstrains.thermal(T, thermal_expansion=1.2e-5, reference_temperature=300.))
    return m.step(target=u, progress=False, incrementation=steps.fixed(nsteps),
                  solver_options=solvers.newton(relative_tolerance=1.e-10, absolute_tolerance=1.e-9)), T


@pytest.mark.parametrize("field", [True, False])
def test_zero_reaction_under_free_expansion(field):
    step, _ = _bar(restrained=False, field=field)
    result = step.solve_result()
    x = step.solution.function_space.tabulate_dof_coordinates()[:, :2]
    np.testing.assert_allclose(step.solution.x.array.reshape(-1, 2), .006*x, atol=1.e-11)
    np.testing.assert_allclose(step.state.stress.values, 0., atol=1.e-7)
    np.testing.assert_allclose(step.state.equivalent_plastic_strain.values, 0., atol=1.e-11)
    assert step.energy_history[-1].elastic_strain_energy < 1.e-12
    assert "external_work" not in result.histories


@pytest.mark.parametrize("portable", [False, True])
def test_hot_bar_subset_restart_and_input_freeze(tmp_path, portable):
    step, T = _bar()
    T.value.x.array[:] = 350.  # mutating a source after construction cannot change its path
    step.solve(until=.5)
    checkpoint = step.save_checkpoint(tmp_path / "hot.npz", portable=portable)
    changed, _ = _bar(target=700.)
    with pytest.raises(ValueError):
        changed.load_checkpoint(checkpoint)
    resumed, _ = _bar()
    resumed.load_checkpoint(checkpoint)
    result = resumed.solve_result()
    sigma = -(300.+2000.*.006)/1.01
    plastic = -.006-sigma/200000.
    np.testing.assert_allclose(results.component(result.fields["S"], "ZZ"), sigma, rtol=1.e-8)
    np.testing.assert_allclose(results.component(result.fields["PE"], "ZZ"), plastic, rtol=1.e-8)
    np.testing.assert_allclose(results.component(result.fields["S"], "θθ"), 0., atol=1.e-7)
    # Only the stored elastic energy is checked; no thermal dissipation model is assumed.
    expected = np.pi*2.*sigma**2/(2.*200000.)
    assert resumed.energy_history[-1].elastic_strain_energy == pytest.approx(expected, rel=1.e-8)


def test_thermal_source_rejects_ambiguous_parameters():
    with pytest.raises(ValueError, match="together"):
        eigenstrains.thermal(500., thermal_expansion=1.e-5)
    with pytest.raises(ValueError, match="positive"):
        _bar(target=-1.)
    with pytest.raises(NotImplementedError, match="plane strain"):
        _bar(assumption="plane_stress")
