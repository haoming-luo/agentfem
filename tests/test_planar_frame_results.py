# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Frame evidence on an independent straight cantilever, not a pipe element."""

import numpy as np
import pytest
import ufl
from mpi4py import MPI

from agentfem import fields, mesh, models, operators, studies, units


def _line(*, load=(2., -3., 4.), system=None, kind="planar_frame",
          spring=False, comm=MPI.COMM_SELF):
    xy = np.array([[2., 5.], [3., 5.], [4., 5.]])
    cells = np.array([[0, 1], [1, 2]])
    if comm.rank:
        xy, cells = xy[:0], cells[:0]
    line = mesh.from_arrays(coordinates=xy, cells=cells, cell_type="interval",
                            ghost_mode="shared_facet", comm=comm)
    model = models.create(study=studies.static_solid(dimension=2, assumption="plane_stress"),
                          mesh=line, units=system)
    q = model.field(fields.vector_unknown(line, dim=3, name="test_field"))
    model.fix(q, on=mesh.face(line, axis="x", value=2.))
    end = mesh.face(line, axis="x", value=4.)
    u, v = q.trial, q.test
    stiffness = operators.from_ufl(
        (90*u[0].dx(0)*v[0].dx(0) + 50*u[2].dx(0)*v[2].dx(0)
         + 20*(u[1].dx(0)-u[2])*(v[1].dx(0)-v[2]))*ufl.dx, name="member", kind=kind)
    if spring:
        stiffness += operators.from_ufl(10*u[1]*v[1]*end.measure,
                                        name="vertical_spring", kind="elastic_support")
    force = operators.from_ufl(ufl.dot(ufl.as_vector(load), v)*end.measure, name="tip")
    return q, model.step(target=q, K=stiffness, F=force)


def test_frame_split_and_change_of_origin(tmp_path):
    q, step = _line(system=units.consistent(length="m", time="s", force="N"))
    result = step.solve_result(output=tmp_path/"frame.xdmf", strict_output=True)
    # About (0,0): 4*(-3) - 5*2 + 4 = -18; about support: 2*(-3)+4 = -2.
    assert result.quantity("external_moment_resultant") == pytest.approx(-18.)
    assert result.quantity("reaction_moment_resultant") == pytest.approx(18.)
    assert result.quantity("external_force_resultant") == pytest.approx([2., -3.])
    assert result.quantity("reaction_force_resultant") == pytest.approx([-2., 3.])
    assert result.quantities["external_force_resultant"].unit == "N"
    assert result.quantities["reaction_moment_resultant"].unit == "N*m"
    assert set(result.fields) == {"U", "Rz"}
    U, R = result.fields["U"], result.fields["Rz"]
    assert (U.unit, R.unit) == ("m", "rad")
    assert R.field.ufl_shape == ()
    x = q.value.x.array.reshape(-1, 3)
    assert np.max(np.abs(x[:, 2])) > 0.
    np.testing.assert_allclose(U.field.x.array.reshape(-1, 3), x*[1., 1., 0.])
    np.testing.assert_allclose(R.field.x.array, x[:, 2])
    shifted = step.solve_result(moment_reference=(2., 5.))
    assert shifted.quantity("external_moment_resultant") == pytest.approx(-2.)
    assert shifted.quantity("reaction_moment_resultant") == pytest.approx(2.)
    assert shifted.metadata["static_equilibrium"]["moment_about_origin"]["origin"] == [2., 5.]


def test_saved_frame_deforms_only_by_translation(tmp_path):
    pytest.importorskip("pyvista")
    from agentfem.results import read_visualization_frame
    _, step = _line(load=(0., 0., 7.))
    path = tmp_path / "section.xdmf"
    step.solve_result(output=path, strict_output=True)
    grid = read_visualization_frame(path)
    assert grid.point_data["U"].shape == (3, 3)
    np.testing.assert_array_equal(grid.point_data["U"][:, 2], 0.)
    assert np.max(np.abs(grid.point_data["Rz"])) > .01
    assert "test_field" not in grid.array_names


def test_pure_couple_and_unknown_units():
    _, step = _line(load=(0., 0., -7.))
    result = step.solve_result(moment_reference=[7., -3.])
    assert result.quantity("external_force_resultant") == pytest.approx([0., 0.])
    assert result.quantity("external_moment_resultant") == pytest.approx(-7.)
    assert result.quantity("reaction_moment_resultant") == pytest.approx(7.)
    assert result.quantity("relative_moment_balance_error") < 1.e-12
    assert result.quantities["external_moment_resultant"].unit is None
    assert result.fields["U"].unit is None and result.fields["Rz"].unit == "rad"


def test_spring_support_and_moment_arm():
    _, step = _line(spring=True, system=units.consistent(length="mm", time="s", force="N"))
    result = step.solve_result(moment_reference=[2., 5.])
    vertical = result.quantity("elastic_support_force_resultant")[1]
    assert abs(vertical) > .1
    assert result.quantity("elastic_support_moment_resultant") == pytest.approx(2.*vertical)
    assert result.quantity("reaction_moment_resultant") == pytest.approx(2.)
    assert result.quantities["moment_balance_residual"].unit == "N*mm"
    assert result.fields["U"].unit == "mm"


def test_frame_rejects_bad_reference_before_solve():
    _, step = _line()
    for invalid in ([0.], [1., 2., 3.], [np.inf, 2.], ["0", "1"]):
        with pytest.raises(ValueError, match="moment_reference"):
            step.solve_result(moment_reference=invalid)
    assert step.problem.last_solve_info is None


def test_no_role_inference_from_block_size(tmp_path):
    import h5py
    _, step = _line(kind="custom_operator", system=units.si())
    with pytest.raises(ValueError, match="requires declared"):
        step.solve_result(moment_reference=[0., 0.])
    result = step.solve_result(output=tmp_path/"untyped.xdmf", strict_output=True)
    assert set(result.fields) == {"test_field"}
    assert not result.metadata["field_output"]["warp_compatible"]
    with h5py.File(tmp_path/"untyped.h5") as saved:
        assert not saved.attrs["warp_compatible"]
        assert set(saved["Frames/0000/Point"]) == {"test_field"}
    assert result.fields["test_field"].unit is None
    assert "reaction_force_resultant" not in result.quantities
    assert result.metadata["static_equilibrium"]["status"] == "unavailable"


def test_wrong_dimension_cannot_be_declared_a_planar_frame():
    domain = mesh.rectangle((0., 0.), (1., 1.), (1, 1), comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=2, assumption="plane_stress"),
                          mesh=domain)
    q = model.field(fields.vector_unknown(domain, dim=3))
    K = operators.from_ufl(ufl.dot(q.trial, q.test)*ufl.dx, name="K", kind="planar_frame")
    F = operators.from_ufl(q.test[0]*ufl.dx, name="load")
    step = model.step(target=q, K=K, F=F)
    with pytest.raises(ValueError, match="Cartesian line"):
        step.solve_result()
    assert step.problem.last_solve_info is None


def test_planar_mpi_resultant_counts_owners_once():
    comm = MPI.COMM_WORLD
    if comm.size != 2:
        pytest.skip("Two ranks, one element per partition.")
    _, step = _line(comm=comm)
    with pytest.raises(ValueError, match="identical coordinates"):
        step.solve_result(moment_reference=(float(comm.rank), 0.))
    answer = step.solve_result(moment_reference=(2., 5.))
    assert answer.quantity("external_moment_resultant") == pytest.approx(-2.)
    assert answer.quantity("reaction_moment_resultant") == pytest.approx(2.)
    assert answer.quantity("force_balance_error") < 1.e-11


def test_spatial_beam_shift_includes_tip_torque():
    domain = mesh.from_arrays(coordinates=np.array([[2., 5., 1.], [4., 5., 1.]]),
                              cells=np.array([[0, 1]]), cell_type="interval", comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=3), mesh=domain)
    q = model.field(fields.vector_unknown(domain, dim=6))
    model.fix(q, on=mesh.face(domain, axis="x", value=2.))
    end = mesh.face(domain, axis="x", value=4.)
    K = operators.euler_bernoulli_beam_operator(q.trial, q.test, frame=np.eye(3),
                                                rigidities=(100., 60., 5., 3.))
    F = operators.from_ufl((2*q.test[2] + 3*q.test[3])*end.measure, name="tip")
    result = model.step(target=q, K=K, F=F).solve_result(moment_reference=[2., 5., 1.])
    np.testing.assert_allclose(result.quantity("external_moment_resultant"), [3., -4., 0.])
    np.testing.assert_allclose(result.quantity("reaction_moment_resultant"), [-3., 4., 0.], atol=1.e-12)
