"""Private section state uses existing distributed quadrature and restart."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem.constitutive._surface_quadrature import SurfaceSectionQuadrature
from agentfem.constitutive.finite_strain_plasticity import FiniteStrainJ2Logarithmic
from test_linear_shell_foundation import roof


def test_refined_layers_share_layout_not_material_history():
    _, W, _, _ = roof(2, flat=True, comm=MPI.COMM_WORLD)
    law = FiniteStrainJ2Logarithmic(young=1000., poisson=.3,
                                   yield_stress=15., hardening_modulus=200.)
    # A live assembly and its fresh restart target can coexist.
    runs = [SurfaceSectionQuadrature(W.mesh, law, thickness=.1, layers=31) for _ in range(2)]
    for run in runs:
        for name, source in run.layers[0].committed.items():
            last = run.layers[-1].committed[name]
            assert last.function.function_space is source.function.function_space
            assert not np.shares_memory(source.function.x.array, last.function.x.array)
            assert not np.shares_memory(last.function.x.array, run.layers[-1].trial[name].function.x.array)
            np.testing.assert_array_equal(source.values, last.values)


def test_section_collective_failure_and_checkpoint(tmp_path):
    comm = MPI.COMM_WORLD
    _, W, _, _ = roof(2, flat=True, comm=comm)
    material = FiniteStrainJ2Logarithmic(young=210000., poisson=.3,
                                      yield_stress=250., hardening_modulus=1000.)
    state = SurfaceSectionQuadrature(W.mesh, material, thickness=.2, layers=3)
    count = state.reference_field.point_count
    F = np.broadcast_to(np.diag([1.02, 1.005, 1.]), (count, 3, 3, 3)).copy()
    state.update(F, time=.1, dt=.1)
    state.commit()
    accepted = state.snapshot()
    next_F = F.copy(); next_F[:, :, 0, 0] += .002
    state.update(next_F, time=.2, dt=.1)
    change = np.linalg.norm(state.transaction.trial["resultants"].values-accepted["resultants"])
    assert comm.allreduce(change, op=MPI.SUM) > 0
    invalid = next_F.copy()
    owner = min(rank for rank, number in enumerate(comm.allgather(count)) if number)
    if comm.rank == owner:
        invalid[:] = np.nan
    with pytest.raises(RuntimeError, match="rejected collectively"):
        state.update(invalid, time=.2, dt=.1)
    for name, value in accepted.items():
        np.testing.assert_array_equal(state.transaction.committed[name].values, value)
        np.testing.assert_array_equal(state.transaction.trial[name].values, value)
    path = comm.bcast(str(tmp_path/"section.npz") if comm.rank == 0 else None, root=0)
    state.save(path)
    restored = SurfaceSectionQuadrature(W.mesh, material, thickness=.2, layers=3)
    restored.load(path)
    for name, value in accepted.items():
        np.testing.assert_array_equal(restored.snapshot()[name], value)
    state.update(next_F, time=.2, dt=.1)
    restored.update(next_F, time=.2, dt=.1)
    for name in state.transaction.trial:
        np.testing.assert_array_equal(state.transaction.trial[name].values,
                                      restored.transaction.trial[name].values)
    changed = SurfaceSectionQuadrature(W.mesh, material, thickness=.21, layers=3)
    with pytest.raises(ValueError, match="differs"):
        changed.load(path)


def test_section_output_distinguishes_gauss_points_from_surfaces():
    _, W, _, _ = roof(2, flat=True, comm=MPI.COMM_WORLD)
    law = FiniteStrainJ2Logarithmic(young=2000., poisson=.3, yield_stress=10., hardening_modulus=100.)
    section = SurfaceSectionQuadrature(W.mesh, law, thickness=.2, layers=3)
    name = "equivalent_plastic_strain"
    for i, layer in enumerate(section.layers, 1):
        layer.committed[name].assign(np.full_like(layer.committed[name].values, .01*i))
        layer.trial[name].assign(np.full_like(layer.trial[name].values, .9))
    for i, xi in enumerate((-np.sqrt(.6), 0., np.sqrt(.6)), 1):
        field, meta = section.accepted_section_field(name, point=i)
        assert field.name == f"{name}_SP{i}"
        assert meta["reference_offset"] == pytest.approx(.1*xi)
        np.testing.assert_allclose(field.x.array, .01*i)
    with pytest.raises(ValueError, match="Section point"):
        section.accepted_section_field(name, point=0)
