# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Exercise the public Gmsh boundary on geometries independent of any study."""

import numpy as np
import pytest
from mpi4py import MPI
from agentfem import mesh

gmsh = pytest.importorskip("gmsh")
PARAMS = dict(size_min=0.015, size_max=0.18, distance_min=0.08, distance_max=0.4)
OPTIONS = (
    "Mesh.MeshSizeMin",
    "Mesh.MeshSizeMax",
    "Mesh.MeshSizeFactor",
    "Mesh.MeshSizeFromPoints",
    "Mesh.MeshSizeFromCurvature",
    "Mesh.MeshSizeExtendFromBoundary",
)


@pytest.fixture
def cad():
    if gmsh.isInitialized():
        pytest.skip("The surrounding test process already owns a CAD session.")
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("test")
        yield gmsh.model
    finally:
        gmsh.finalize()


def square(model):
    tag = model.occ.addRectangle(0, 0, 0, 1, 1)
    model.occ.synchronize()
    model.addPhysicalGroup(2, [tag], 12)
    model.setPhysicalName(2, 12, "sheet")
    return [
        t for _, t in model.getEntities(0) if np.allclose(model.getValue(0, t, []), 0)
    ]


@pytest.mark.parametrize(
    "args",
    [
        {"size_min": 0},
        {"size_min": 0.18},
        {"size_max": None},
        {"distance_min": -1},
        {"distance_max": 0.08},
        {"distance_max": np.nan},
        {"size_max": np.inf},
        {"size_max": True},
        {"point_tags": []},
        {"point_tags": [1, 1]},
        {"point_tags": [0]},
        {"point_tags": [False]},
        {"point_tags": [1.0]},
        {"dimension": 1},
        {"dimension": 2.0},
    ],
)
def test_invalid_grading_rejected_before_cad(args):
    with pytest.raises(ValueError):
        mesh.generate_graded_gmsh(**{**PARAMS, "point_tags": [1], **args})


def test_local_refinement_mesh_tags_and_process_settings(cad):
    tags = square(cad)
    gmsh.option.setNumber("Mesh.MeshSizeFactor", 1.7)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.35)
    original = [gmsh.option.getNumber(k) for k in OPTIONS]
    sizing = mesh.generate_graded_gmsh(**PARAMS, point_tags=tags)
    assert sizing["point_tags"] == tags and sizing["size_min"] == 0.015
    assert not len(cad.mesh.field.list())
    assert original == [gmsh.option.getNumber(k) for k in OPTIONS]
    pts = cad.mesh.getNodes()[1].reshape(-1, 3)[:, :2]
    assert (np.linalg.norm(pts, axis=1) < 0.14).sum() > 4 * (
        np.linalg.norm(pts - 1, axis=1) < 0.14
    ).sum()
    imported = mesh.import_gmsh_model(cad, MPI.COMM_SELF, gdim=2)
    assert np.all(imported.cell_tags.values == 12)
    assert mesh.audit_quality(imported.domain, strict=True).acceptable
    with pytest.raises(ValueError, match="without previous"):
        mesh.generate_graded_gmsh(**PARAMS, point_tags=tags)


def test_failure_restores_options_and_fields(cad, monkeypatch):
    tags = square(cad)
    original = [gmsh.option.getNumber(k) for k in OPTIONS]

    def fail(_):
        assert len(cad.mesh.field.list()) == 2
        raise RuntimeError("synthetic generator rejection")

    with monkeypatch.context() as m:
        m.setattr(cad.mesh, "generate", fail)
        with pytest.raises(RuntimeError, match="synthetic"):
            mesh.generate_graded_gmsh(**PARAMS, point_tags=tags)
    assert not len(cad.mesh.field.list())
    assert original == [gmsh.option.getNumber(k) for k in OPTIONS]
    cad.mesh.generate(2)
    assert len(cad.mesh.getNodes()[0]) > 3


def test_existing_fields_unknown_points_and_dimensions(cad):
    tags = square(cad)
    with pytest.raises(ValueError, match="dimension"):
        mesh.generate_graded_gmsh(**PARAMS, point_tags=tags, dimension=3)
    with pytest.raises(ValueError, match="Unknown point"):
        mesh.generate_graded_gmsh(**PARAMS, point_tags=[123456])
    prior = cad.mesh.field.add("MathEval")
    cad.mesh.field.setString(prior, "F", "0.12")
    cad.mesh.field.setAsBackgroundMesh(prior)
    with pytest.raises(ValueError, match="without previous"):
        mesh.generate_graded_gmsh(**PARAMS, point_tags=tags)
    np.testing.assert_array_equal(cad.mesh.field.list(), [prior])
    assert cad.mesh.field.getString(prior, "F") == "0.12"


def test_two_feature_volume(cad):
    tag = cad.occ.addBox(0, 0, 0, 1, 1, 1)
    cad.occ.synchronize()
    cad.addPhysicalGroup(3, [tag], 21)
    tags = [t for _, t in cad.getEntities(0) if sum(cad.getValue(0, t, [])) in (0, 3)]
    assert len(tags) == 2
    mesh.generate_graded_gmsh(
        point_tags=tags, size_min=0.06, size_max=0.28, distance_max=0.4, dimension=3
    )
    volume = mesh.import_gmsh_model(cad, MPI.COMM_SELF, gdim=3)
    assert mesh.audit_quality(volume.domain).valid
    assert mesh.summarize_mesh(volume.domain).topological_dim == 3
    assert set(volume.cell_tags.values) == {21}
