# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Rigid translation: the displacement is time times velocity, never velocity."""
from itertools import permutations
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import pytest
from dolfinx import fem, mesh
from mpi4py import MPI

from agentfem import constitutive, fields, models, results, state, studies


def translation():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1)
    model = models.create(mesh=domain, study=studies.dynamic_solid(
        dimension=2, assumption="plane_stress", method="explicit"))
    u = model.field(fields.displacement(domain))
    model.material(constitutive.isotropic_elastic(young=100., poisson=.25, density=2.))
    step = model.step(target=u, dt=.001, steps=3, save_every=2, progress=False)
    step.state.v.x.array.reshape(-1, 2)[:] = [2., -.5]
    return step


@pytest.mark.parametrize("order", [*permutations("UVS"), "V", "S", "VS", "SV"])
@pytest.mark.parametrize("scale", [0., 2.])
def test_translation_geometry_is_independent_of_saved_fields(tmp_path, order, scale):
    step = translation()
    u, v = step.state.u, step.state.v
    stress = fem.Function(fem.functionspace(u.function_space.mesh, ("DG", 0)), name="P22")
    selected = [{"U": u, "V": v, "S": stress}[key] for key in order]
    path = tmp_path / "motion.xdmf"

    def record(info):
        # Manufactured cell signal independent of the rigid body motion.
        stress.interpolate(lambda x: x[0] + info.time)
        writer.write_fields(info.time, *selected, geometry_displacement=u if "U" not in order else None)

    with results.UnifiedXDMFTimeSeries(path, deformation_scale=scale) as writer:
        result = step.solve_result(on_frame=record)
    expected = {}
    if "U" in order:
        expected.update(U="m", UMAG="m")
    if "V" in order:
        expected["Velocity"] = "m/s"
    if "S" in order:
        expected["P22"] = "Pa"
    writer.attach_to(result, units=expected)
    assert {name: item.unit for name, item in result.fields.items() if item.artifact} == expected
    frames = ET.parse(path).findall(".//Grid[@GridType='Uniform']")
    times = [0., .002, .003]
    assert [float(f.find("Time").get("Value")) for f in frames] == times
    with h5py.File(writer.h5_path) as store:
        primary = "U" if "U" in order else ("Velocity" if order[0] == "V" else "P22")
        assert store.attrs["primary_field"] == primary
        assert store.attrs["primary_physical_components"] == (1 if primary == "P22" else 2)
        assert store.attrs["primary_storage_components"] == (1 if primary == "P22" else 3)
        assert bool(store.attrs["warp_compatible"]) == ("U" in order)
        X = store["Mesh/ReferenceGeometry"][:]
        centers = X[store["Mesh/Topology"][:], 0].mean(axis=1)
        V = np.broadcast_to([2., -.5, 0.], X.shape)
        for i, t in enumerate(times):
            group = store[f"Frames/{i:04d}"]
            assert set(group["Point"]) | set(group["Cell"]) == set(expected)
            np.testing.assert_allclose(group["Geometry"][:], X + scale*t*V, rtol=0., atol=1.e-14)
            if "U" in order:
                np.testing.assert_allclose(group["Point/U"][:], t*V, atol=1.e-14)
                np.testing.assert_allclose(group["Point/UMAG"][:], np.linalg.norm(t*V, axis=1))
            if "V" in order:
                np.testing.assert_allclose(group["Point/Velocity"][:], V, atol=1.e-14)
            if "S" in order:
                np.testing.assert_allclose(group["Cell/P22"][:], centers + t)


@pytest.mark.parametrize("save_u", [False, True])
def test_step_and_writer_agree_on_motion_aliases(tmp_path, save_u):
    step = translation()
    selected = (step.state.v, step.state.u) if save_u else (step.state.v,)
    path = tmp_path/"reference.xdmf"
    result = step.solve_result(output=path, fields=selected)
    metadata = result.metadata["field_output"]
    assert metadata["warp_field"] == ("U" if save_u else None)
    with h5py.File(path.with_suffix(".h5")) as store:
        assert bool(store.attrs["warp_compatible"]) == metadata["warp_compatible"] == save_u
        expected = {"Velocity", "U", "UMAG"} if save_u else {"Velocity"}
        assert set(store["Frames/0002/Point"]) == expected


@pytest.mark.parametrize("hidden", [False, True])
def test_discontinuous_nodal_motion_keeps_both_sides_of_a_joint(tmp_path, hidden):
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1)
    space = fem.functionspace(domain, ("DG", 1, (2,)))
    motion = state.second_order_state(space)
    jump = np.array([0., .125])
    motion.u.x.array.reshape(-1, 2)[space.dofmap.cell_dofs(1)] = jump
    motion.v.x.array[:] = 3.
    saved = (motion.v,) if hidden else (motion.u, motion.v)
    with results.UnifiedXDMFTimeSeries(tmp_path/"joint.xdmf", deformation_scale=2.) as writer:
        writer.write_fields(0., *saved, geometry_displacement=motion.u)
    with h5py.File(writer.h5_path) as store:
        nodes = store["Mesh/Topology"][:]
        X = store["Mesh/ReferenceGeometry"][:]
        frame = store["Frames/0000"]
        assert len(X) == 6 and not set(nodes[0]).intersection(nodes[1])
        np.testing.assert_allclose(X[nodes], domain.geometry.x[domain.geometry.dofmaps[0]],
                                   rtol=0., atol=5*np.finfo(float).eps)
        expected = X.copy()
        expected[nodes[1], :2] += 2*jump
        np.testing.assert_array_equal(frame["Geometry"][:], expected)
        np.testing.assert_array_equal(frame["Point/Velocity"][:, :2], 3.)
        assert ("U" in frame["Point"]) is not hidden


def test_unusable_or_changed_geometry_rejected_before_publication(tmp_path):
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1)
    space = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    motion = state.second_order_state(space, displacement_name="motion", velocity_name="speed")
    stress = fem.Function(fem.functionspace(domain, ("DG", 0)), name="P22")
    with results.UnifiedXDMFTimeSeries(tmp_path/"trial.xdmf", deformation_scale=1.) as writer:
        for invalid in (motion.v, motion.a, motion.v_mid, motion.v.copy(name="U"),
                        -motion.v, 2 * motion.v, motion.v + motion.v, motion.a / 2,
                        motion.u - motion.v, (motion.v + motion.u).copy(name="U"),
                        fem.Function(space, name="Velocity")):
            with pytest.raises(ValueError, match="non-displacement"):
                writer.write_fields(0., invalid)
            with pytest.raises(ValueError, match="requires a displacement"):
                writer.write_fields(0., stress, geometry_displacement=invalid)
        with pytest.raises(ValueError, match="nodal"):
            writer.write_fields(0., stress)
        with pytest.raises(ValueError, match="same field"):
            writer.write_fields(0., motion.u, geometry_displacement=motion.u_next)
        with pytest.raises(ValueError, match="mesh"):
            other = fields.displacement(mesh.create_unit_square(MPI.COMM_SELF, 1, 1))
            writer.write_fields(0., stress, geometry_displacement=other)
        with pytest.raises(ValueError, match="displacement"):
            writer.write_fields(0., motion.v, geometry_displacement=stress)
        assert not writer.h5_path.exists()
        writer.write_fields(0., motion.u, geometry_displacement=motion.u)
        motion.v.value.name = motion.u.value.name
        with pytest.raises(ValueError, match="role"):
            writer.write_fields(1., motion.v)
        writer.write_fields(1., motion.u)
    with h5py.File(writer.h5_path) as store:
        assert len(store["Frames"]) == 2


def test_scaled_rate_is_not_published_as_displacement(tmp_path):
    step = translation()
    rate = -2 * step.state.v
    with results.UnifiedXDMFTimeSeries(tmp_path/"rate.xdmf") as writer:
        writer.write_fields(0., rate)
    with h5py.File(writer.h5_path) as store:
        assert not store.attrs["warp_compatible"]
        frame = store["Frames/0000"]
        name = rate.value.name
        assert set(frame["Point"]) == {name}
        np.testing.assert_array_equal(frame["Geometry"][:], store["Mesh/ReferenceGeometry"][:])
        np.testing.assert_array_equal(frame["Point"][name][:, :2], rate.x.array.reshape(-1, 2))
