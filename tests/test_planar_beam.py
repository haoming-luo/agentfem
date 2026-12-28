# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent axial patch, end load transport and failure recovery."""
import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem import fields, mesh, operators, problems, results


def line():
    domain = mesh.from_arrays(cells=np.array([[1, 0], [1, 2]]),
                              coordinates=np.array([[0., 0., 0.], [0., .4, 0.], [0., 2., 0.]]),
                              cell_type="interval", comm=MPI.COMM_SELF)
    q = fields.vector_unknown(domain, dim=6, name="beam")
    basis = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    return q, basis, mesh.face(domain, axis=1, value=2., name="end", tag=4)


@pytest.mark.parametrize("law,ea", [("total", 4.), ("incremental", 7.)])
def test_rotated_beam_patch(law, ea):
    q, basis, tip = line()
    rod = operators.PlanarBeam(q, frame=basis, axial_rigidity=ea,
                               bending_rigidity=3., formulation=law)
    if law == "incremental":
        rod.integration("start")
    q.value.sub(1).interpolate(lambda x: .05*x[1])
    w = q.value.copy()
    w.sub(1).interpolate(lambda x: x[1])
    def virtual(form):
        return fem.assemble_scalar(fem.form(ufl.action(form, w)))
    assert virtual(rod.internal) == pytest.approx(2*ea*.05)
    assert virtual(rod.pressure_work(on=tip, pressure=4., area=.3)) == pytest.approx(-2.4)
    mass = operators.euler_bernoulli_mass_operator(
        q.trial, q.test, frame=basis, line_density=3., polar_inertia=.2,
        planar_configuration=rod.previous)
    w.sub(1).interpolate(lambda x: np.ones_like(x[1]))
    assert virtual(ufl.action(mass.expression, w)) == pytest.approx(6.)
    rod.commit()
    assert virtual(ufl.action(mass.expression, w)) == pytest.approx(6.3)
    with pytest.raises(ValueError):
        rod.pressure_work(on=tip, pressure=1., area=1., normal=(.5, .5))


def test_pressure_updates_only_on_acceptance():
    q, basis, _ = line()
    rod = operators.PlanarBeam(q, frame=basis, axial_rigidity=1.,
                               bending_rigidity=3., formulation="incremental",
                               transport="incremental")
    def vector():
        return results.sample_cell_vertices(rod.area_map, at=(0., 2., 0.))
    rod.integration("midpoint")
    q.value.x.array[5::6] = .4
    assert np.linalg.norm(vector()) == pytest.approx(1.)
    rod.commit()
    saved = vector()
    rod.integration("start")
    q.value.x.array[5::6] = .7
    np.testing.assert_allclose(vector(), saved + .3*np.array([-saved[1], saved[0]]))
    q.value.x.array[5] = np.nan
    with pytest.raises(ValueError):
        rod.commit()
    q.value.x.array[:] = rod.previous.x.array
    np.testing.assert_allclose(vector(), saved)


def test_ramp_failure_restores_load_and_guess(monkeypatch):
    q, basis, _ = line()
    problem = problems.NonlinearVariationalProblem(None, q.value)
    q.value.x.array[:] = 7.
    seen = []

    def fail():
        q.value.x.array[:] = 4.
        if len(seen) == 2:
            raise RuntimeError("rejected trial")
        from types import SimpleNamespace
        problem.last_solve_info = SimpleNamespace(converged=True)

    monkeypatch.setattr(problem, "solve", fail)
    with pytest.raises(RuntimeError, match="rejected trial"):
        problem.solve_ramp(start=.5, target=1., set_load=seen.append, subdivisions=4)
    assert seen == [.625, .75, .5]
    assert np.all(q.value.x.array == 7.) and problem.last_solve_info is None
