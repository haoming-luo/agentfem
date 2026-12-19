"""Standard result output must keep translation separate from section DOFs."""

import numpy as np
import pytest
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

from agentfem import fields, models, operators, problems, solvers, studies
from test_linear_shell_foundation import roof, shell_operators, mitc4_operator
from test_reissner_mindlin_plate import setup as plate
from test_timoshenko_beam import setup as beam


@pytest.mark.parametrize("kind", ["beam", "plate", "shell", "mitc4"])
def test_standard_physical_fields_and_viewer(tmp_path, kind):
    if kind == "beam":
        domain, W, v, op, _ = beam()
        root = fem.locate_dofs_geometrical(W, lambda x: x[0] < 1e-12)
        bc = fem.dirichletbc(np.zeros(6), root, W)
        L = v[1]*ufl.dx
    else:
        if kind == "plate":
            domain, W, v, op, _ = plate(4, .1)
            L = v[0]*ufl.dx
        else:
            domain, W, v, op = roof(4, flat=True, operator=(
                mitc4_operator if kind == "mitc4" else operators.linear_shell_operator))
            L = ufl.split(v)[0][2]*ufl.dx
        facets = mesh.locate_entities_boundary(domain, 1, lambda x: np.ones(x.shape[1], bool))
        bc = fem.dirichletbc(fem.Function(W), fem.locate_dofs_topological(W, 1, facets))
    state = fem.Function(W, name="generalized_unknown")
    path = tmp_path/f"{kind}.xdmf"
    assumption = {"plate": "plane_stress", "mitc4": "shell"}.get(kind, kind)
    study = studies.linear_static(physics="solid_mechanics", dimension=domain.geometry.dim,
                                  assumption=assumption)
    model = models.create(study=study, mesh=domain, name=kind)
    target = model.field(fields.UnknownField("generalized", W, state, ufl.TrialFunction(W), v))
    step = model.step(target=target, K=op, F=operators.from_ufl(L, name="load"),
                      constraints=[bc], output=path)
    result = step.solve_result(strict_output=True)
    assert "generalized_unknown" not in result.fields
    assert result.fields["U"].field.ufl_shape == (3,)
    rotation = "SLOPE" if kind == "plate" else "UR"
    assert result.fields[rotation].unit == "rad"
    nonconforming = kind in {"shell", "plate"}
    if nonconforming:
        assert result.fields[rotation].location == "cells"
        assert result.fields[rotation].processing["representation"] == "nonconforming_facet_moments"
        assert result.fields[rotation + "_CELL"].processing["interelement_smoothing"] is False
    pv = pytest.importorskip("pyvista")
    reader = pv.get_reader(path)
    grid = reader.read()
    if isinstance(grid, pv.MultiBlock):
        grid = grid.combine()
    assert grid.point_data["U"].shape[1] == 3
    assert np.isfinite(grid.point_data["U"]).all()
    assert np.max(np.abs(grid.point_data["U"])) > 0
    if kind == "plate":
        np.testing.assert_allclose(grid.point_data["U"][:, :2], 0.)
    assert rotation + ("_CELL" if nonconforming else "") in grid.array_names
    if kind == "mitc4":
        assert grid.n_cells == 16
        assert grid.point_data["UR"].shape == (25, 3)
        assert "UR_CELL" not in grid.array_names
    assert abs(result.quantities["energy_balance_error"].value) < 1e-8


def _distributed_roof(comm, operator, output=None):
    domain, W, v, op = roof(8, distorted=True, comm=comm, operator=operator)
    dofs = []
    for selector, components in (
        (lambda x: np.isclose(x[0], 0), ((0, 0), (1, 1), (1, 2))),
        (lambda x: np.isclose(x[1], 0), ((0, 1), (1, 0), (1, 2))),
        (lambda x: np.isclose(x[0], 25), ((0, 1), (0, 2))),
    ):
        facets = mesh.locate_entities_boundary(domain, 1, selector)
        for field, axis in components:
            dofs.extend(fem.locate_dofs_topological(W.sub(field).sub(axis), 1, facets))
    bc = fem.dirichletbc(fem.Function(W), np.unique(dofs).astype(np.int32))
    L = -90*ufl.split(v)[0][2]*ufl.dx
    state = fem.Function(W)
    step = problems.linear_static(op, operators.from_ufl(L, name="load"), solution=state, bcs=[bc],
        solver_options=solvers.LinearSolverOptions(factor_solver_type="mumps"))
    result = step.solve_result(output=output, strict_output=True)
    energy2 = comm.allreduce(fem.assemble_scalar(fem.form(
        ufl.action(ufl.action(op.expression, state), state))), op=MPI.SUM)
    work = comm.allreduce(fem.assemble_scalar(fem.form(ufl.action(L, state))), op=MPI.SUM)
    u = result.fields["U"].field
    xyz = u.function_space.tabulate_dof_coordinates()
    count = u.function_space.dofmap.index_map.size_local
    mask = np.isclose(xyz[:count, 0], 0) & np.isclose(xyz[:count, 1], 25*np.sin(np.deg2rad(40)))
    peak = comm.allreduce(float(u.x.array.reshape(-1, 3)[:count][mask, 2].sum()), op=MPI.SUM)
    assert comm.allreduce(int(mask.sum()), op=MPI.SUM) == 1
    assert energy2 == pytest.approx(work, rel=1e-8)
    owned = np.column_stack((xyz[:count], u.x.array.reshape(-1, 3)[:count]))
    all_values = np.concatenate(comm.allgather(owned))
    order = np.lexsort(np.round(all_values[:, :3], 9).T)
    return peak, energy2, all_values[order]


@shell_operators
def test_shell_serial_two_four_rank_equivalence(record_property, tmp_path, operator):
    from pathlib import Path
    comm = MPI.COMM_WORLD
    output = Path(comm.bcast(str(tmp_path/"shell.xdmf") if comm.rank == 0 else None, root=0))
    # Only one rank builds the serial reference. Racing COMM_SELF JITs can
    # otherwise time out on a cold cache while peers enter a WORLD collective.
    reference = None
    if comm.rank == 0:
        try:
            reference = (_distributed_roof(MPI.COMM_SELF, operator), None)
        except Exception as exc:
            reference = (None, repr(exc))
    expected, failure = comm.bcast(reference, root=0)
    if failure is not None:
        pytest.fail(f"Serial shell reference failed on rank 0: {failure}")
    observed = _distributed_roof(comm, operator, output)
    record_property("ranks", comm.size)
    record_property("peak_and_twice_energy", observed[:2])
    np.testing.assert_allclose(observed[:2], expected[:2], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(observed[2], expected[2], rtol=1e-8, atol=1e-10)
    comm.barrier()
    error = None
    if comm.rank == 0:
        try:
            import pyvista as pv
            from agentfem.results import read_visualization_frame
            grid = read_visualization_frame(output)
            if isinstance(grid, pv.MultiBlock):
                grid = grid.combine()
            quad = operator is mitc4_operator
            assert "U" in grid.point_data
            assert ("UR" in grid.point_data if quad else "UR_CELL" in grid.cell_data)
            assert grid.n_cells == (64 if quad else 128)
            assert np.isfinite(grid.point_data["U"]).all()
            if comm.size > 1:
                vtk = pv.get_reader(output.with_suffix(".pvd")).read().combine()
                assert "U" in vtk.point_data
                assert ("UR" in vtk.point_data if quad else "UR_CELL" in vtk.cell_data)
        except Exception as exc:
            error = repr(exc)
    assert comm.bcast(error, root=0) is None


@shell_operators
def test_shell_collective_field_rollback(operator):
    from agentfem.state import field_transaction
    comm = MPI.COMM_WORLD
    _, W, _, _ = roof(3, comm=comm, operator=operator)
    accepted = fem.Function(W)
    accepted.x.array[:] = .125
    before = accepted.x.array.copy()
    with pytest.raises((RuntimeError, ValueError), match="rejected shell trial"):
        with field_transaction(shell=accepted):
            accepted.x.array[:] = 9.
            if comm.rank == comm.size - 1:
                raise ValueError("rejected shell trial")
    np.testing.assert_array_equal(accepted.x.array, before)
    with field_transaction(shell=accepted):
        accepted.x.array[:] = .25
    np.testing.assert_array_equal(accepted.x.array, .25)


@pytest.mark.parametrize("channel", range(6))
def test_beam_section_resultants_constant_strain(channel):
    from types import SimpleNamespace
    from agentfem.results._thin_structure import section_fields, field_unit
    a = np.array([100., 20., 30., 7., 2., 3.])
    _, W, _, op, frame = beam(7, rotated=True, graded=True, rigidities=a)
    strain = np.zeros(6); strain[channel] = .03
    axial, s1, s2, twist, b1, b2 = strain
    state = fem.Function(W)

    def values(x):
        s = frame[0]@x
        u = np.array([axial*s, s1*s+.5*b2*s*s, s2*s-.5*b1*s*s])
        r = np.array([twist*s, b1*s, b2*s])
        return np.vstack((frame.T@u, frame.T@r))

    state.interpolate(values)
    step = SimpleNamespace(system=SimpleNamespace(stiffness=op),
        result_units={"primary": "m", "external_force_resultant": "N"})
    recovered = section_fields(step, state)
    for field, expected in zip(recovered, (a[:3]*strain[:3], a[3:]*strain[3:])):
        np.testing.assert_allclose(field.x.array.reshape(-1, 3),
            np.tile(expected, (field.x.array.size//3, 1)), atol=1e-12)
        assert field._agentfem_processing["basis"] == "beam_section_frame_rows"
    assert field_unit(step, "SF") == "N"
    assert field_unit(step, "SM") == "(N)*m"


def test_shell_resultant_patch_and_default_selection():
    from types import SimpleNamespace
    from agentfem.results._thin_structure import section_fields, field_unit
    _, W, _, op = roof(3, flat=True, distorted=True)
    state = fem.Function(W)
    state.sub(0).interpolate(lambda x: np.array([.02*x[0]+.003*x[1],
                                                .003*x[0]-.01*x[1], 0*x[0]]))
    step = SimpleNamespace(system=SimpleNamespace(stiffness=op),
        result_units={"primary": "m", "external_force_resultant": "N"})
    recovered = {f.name: f for f in section_fields(step, state)}
    expected = 4.32e8*.25*np.array([[.02, .003, 0], [.003, -.01, 0], [0, 0, 0]])
    np.testing.assert_allclose(recovered["SF"].x.array.reshape(-1, 9),
        np.tile(expected.ravel(), (18, 1)), atol=1e-8)
    np.testing.assert_allclose(recovered["SM"].x.array, 0., atol=1e-10)
    assert section_fields(step, state, ()) == ()
    with pytest.raises(ValueError, match="Section outputs"):
        section_fields(step, state, ("S",))
    assert field_unit(step, "SF") == "(N)/m"
    assert field_unit(step, "SM") == "N"
