from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from dolfinx import fem
from mpi4py import MPI
import pytest
import ufl

from agentfem import (
    constitutive,
    datasets,
    fields,
    mesh,
    models,
    provenance,
    results,
    studies,
    surrogates,
)


def test_performance_gather_preserves_rank_local_gc_policy_and_payload(monkeypatch):
    import gc
    from agentfem.results import performance
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip('requires two MPI ranks')
    stages = {'solve': {'seconds':float(comm.rank+1), 'calls':comm.rank+1}}
    if comm.rank == 1:
        stages['rank_one_only'] = .25
    class ObservedComm:
        size = comm.size
        def allgather(self, value):
            assert not gc.isenabled()
            assert value['solve'] == stages['solve']
            return comm.allgather(value)
    monkeypatch.setattr(performance, '_solution_comm', lambda _:ObservedComm())
    before = gc.isenabled()
    selected = comm.rank % 2 == 0
    try:
        (gc.enable if selected else gc.disable)()
        evidence = performance.performance_evidence(stages=stages)
        assert gc.isenabled() == selected
        assert evidence.stages['solve']['seconds'] == float(comm.size)
        assert evidence.stages['solve']['calls_min'] == 1
        assert evidence.stages['solve']['calls_max'] == comm.size
        assert evidence.stages['rank_one_only']['participating_ranks'] == 1
        assert evidence.stages['rank_one_only']['seconds'] == .25
    finally:
        (gc.enable if before else gc.disable)()


def test_collective_manifest_failed_replacement_is_atomic(tmp_path, monkeypatch):
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("collective publication requires at least two ranks")
    directory = Path(comm.bcast(str(tmp_path) if comm.rank == 0 else None, root=0))
    simulation = results.SimulationResult("failed-collective-publication")
    manifest = simulation.write_manifest(directory / "result.json", comm=comm)
    original = manifest.read_bytes()
    replace = Path.replace

    def fail_replace(path, target):
        if Path(target) == manifest:
            assert comm.rank == 0
            raise OSError("injected collective replacement failure")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_replace)
    simulation.add_quantity("new-response", 2.0)
    with pytest.raises(RuntimeError, match="injected collective replacement failure") as caught:
        simulation.write_manifest(manifest, comm=comm)
    assert len(set(comm.allgather(str(caught.value)))) == 1
    assert all(comm.allgather(manifest.read_bytes() == original))
    assert all(comm.allgather(provenance.verify_manifest(manifest).verified))
    assert all(comm.allgather(not list(directory.glob("*.tmp"))))


def test_direct_run_must_agree_before_allocating_a_directory(tmp_path):
    from agentfem import project

    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("requires two ranks")
    directory = Path(comm.bcast(str(tmp_path) if comm.rank == 0 else None, root=0))
    with pytest.raises(ValueError, match="AFM-RUN"):
        project.current_run(project_root=directory, project_name=f"rank{comm.rank}", comm=comm)
    assert not (directory / "outputs").exists()


def test_collective_required_file_agreement_and_loss(tmp_path):
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("collective publication requires at least two ranks")
    directory = Path(comm.bcast(str(tmp_path) if comm.rank == 0 else None, root=0))
    sensor = directory / "sensor.csv"
    manifest = directory / "result.json"
    if comm.rank == 0:
        sensor.write_text("time,u\n0,0\n")
    comm.barrier()
    result = results.SimulationResult("sensor")
    result.add_artifact("sensor", sensor, required=comm.rank != 0)
    with pytest.raises(RuntimeError, match="publication contract differs"):
        result.write_manifest(manifest, comm=comm)
    assert not manifest.exists()
    result.add_artifact("sensor", sensor, required=True)
    result.write_manifest(manifest, comm=comm)
    original = manifest.read_bytes()
    comm.barrier()
    if comm.rank == 0:
        sensor.unlink()
    comm.barrier()
    with pytest.raises(RuntimeError, match="AFM-ARTIFACT.*sensor") as failure:
        result.write_manifest(manifest, comm=comm)
    assert len(set(comm.allgather(str(failure.value)))) == 1
    assert manifest.read_bytes() == original


def test_collective_manifest_self_reference_and_external_integrity(tmp_path):
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("collective publication requires at least two ranks")
    directory = Path(comm.bcast(str(tmp_path) if comm.rank == 0 else None, root=0))
    artifact = directory / "field.bin"
    manifest = directory / "result.json"
    if comm.rank == 0:
        artifact.write_bytes(b"accepted distributed field")
    comm.barrier()
    simulation = results.SimulationResult("collective-publication")
    simulation.add_artifact("field", artifact)
    simulation.add_artifact("result_manifest", manifest)
    for value in (1.0, 2.0):
        simulation.add_quantity("response", value)
        simulation.write_manifest(manifest, comm=comm)
        verified = provenance.verify_manifest(manifest).verified
        assert all(comm.allgather(verified))
        record = json.loads(manifest.read_text(encoding="utf-8"))
        assert set(record["artifacts"]) == {"field"}
        assert simulation.artifacts["result_manifest"] == manifest
        comm.barrier()
    if comm.rank == 0:
        artifact.write_bytes(b"changed distributed field")
    comm.barrier()
    issues = {item["code"] for item in provenance.verify_manifest(manifest).issues}
    assert all(comm.allgather("AFM-SEAL-004" in issues))


def test_performance_evidence_reduces_rank_local_timings_to_one_result():
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed performance evidence requires at least two ranks")

    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 0.25),
        (4, 1),
        comm=MPI.COMM_WORLD,
        cell_type="triangle",
    )
    displacement = fields.displacement(domain).value
    stages = {
        "solve": float(MPI.COMM_WORLD.rank + 1),
        "assembly": {
                "seconds": 0.25 * (MPI.COMM_WORLD.rank + 1),
                "calls": MPI.COMM_WORLD.rank + 1,
            },
    }
    if MPI.COMM_WORLD.rank == 0:
        stages["root_only_output"] = 0.125
    evidence = results.performance_evidence(
        stages=stages,
        solution=displacement,
    )
    simulation = results.SimulationResult("parallel_timing")
    simulation.add_performance(evidence)

    stage = simulation.performance["stages"]["solve"]
    assert stage["seconds"] == pytest.approx(float(MPI.COMM_WORLD.size))
    assert stage["seconds_min"] == pytest.approx(1.0)
    assert stage["seconds_mean"] == pytest.approx(
        0.5 * (MPI.COMM_WORLD.size + 1)
    )
    assembly = simulation.performance["stages"]["assembly"]
    assert assembly["calls"] is None
    assert assembly["calls_min"] == 1
    assert assembly["calls_max"] == MPI.COMM_WORLD.size
    root_only = simulation.performance["stages"]["root_only_output"]
    assert root_only["participating_ranks"] == 1
    assert root_only["calls_min"] == 0
    assert root_only["calls_max"] == 1
    assert simulation.performance["parallel"]["rank_count"] == MPI.COMM_WORLD.size
    manifests = MPI.COMM_WORLD.allgather(
        simulation.collective_manifest(MPI.COMM_WORLD)
    )
    assert all(record == manifests[0] for record in manifests)


def test_abaqus_element_sets_remain_complete_across_partitions(tmp_path):
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed Abaqus ELSET recovery requires at least two ranks")

    source = (
        Path(__file__).parent
        / "fixtures"
        / "abaqus_native_lowering"
        / "two_materials.inp"
    )
    imported = mesh.read_abaqus_mesh(
        source,
        tmp_path / "two-materials.xdmf",
        comm=MPI.COMM_WORLD,
        cell_type="tetra",
        reuse_conversion=False,
    )

    assert imported.element_set("SOFT").name == "SOFT"
    assert imported.element_set("STIFF").name == "STIFF"


def test_point_and_path_sampling_are_partition_independent():
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed point sampling requires at least two MPI ranks")

    domain = mesh.rectangle(
        (0.0, 0.0),
        (2.0, 1.0),
        (8, 4),
        comm=MPI.COMM_WORLD,
        cell_type="triangle",
    )
    V = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    field = fem.Function(V, name="response")
    field.interpolate(lambda x: np.vstack((x[0] + x[1], x[0] - x[1])))
    field.x.scatter_forward()

    points = np.array(
        ((0.0, 0.0), (0.5, 0.25), (1.0, 0.5), (1.5, 0.75), (2.0, 1.0))
    )
    expected = np.column_stack(
        (points[:, 0] + points[:, 1], points[:, 0] - points[:, 1])
    )
    np.testing.assert_allclose(
        results.sample_points(field, points),
        expected,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        results.probe(field, at=(1.0, 0.5)),
        [1.5, 0.5],
    )
    path = results.sample_path(
        field,
        start=(0.0, 0.0),
        end=(2.0, 1.0),
        count=5,
    )
    np.testing.assert_allclose(path.values, expected, atol=1.0e-14)

    grid = results.sample_rectilinear_grid(
        field,
        bbox=(0.0, 2.0, 0.0, 1.0),
        shape=(5, 3),
        reduction="magnitude",
    )
    xx, yy = np.meshgrid(grid.axes[0], grid.axes[1], indexing="xy")
    expected_magnitude = np.sqrt((xx + yy) ** 2 + (xx - yy) ** 2)
    np.testing.assert_allclose(grid.values, expected_magnitude, atol=1.0e-14)
    assert grid.inside.all()


def test_weighted_field_statistics_are_global_and_identical_on_every_rank():
    if MPI.COMM_WORLD.size != 2:
        pytest.skip("weighted-statistics fixture requires exactly two MPI ranks")

    values = np.asarray((0.0, 10.0)) + 10.0 * MPI.COMM_WORLD.rank
    weights = np.asarray((1.0, 2.0))
    statistics = results.weighted_field_statistics(
        values,
        weights,
        quantiles=(0.5, 0.9),
        thresholds=(10.0,),
        location="quadrature_points",
        representation="raw_constitutive_values",
        comm=MPI.COMM_WORLD,
    )

    assert statistics.mean == pytest.approx(70.0 / 6.0)
    assert statistics.quantiles == {0.5: 10.0, 0.9: 20.0}
    assert statistics.threshold_fractions == {10.0: pytest.approx(2.0 / 6.0)}
    assert statistics.total_weight == pytest.approx(6.0)
    assert statistics.sample_count == 4
    summaries = MPI.COMM_WORLD.allgather(statistics.summary())
    assert all(item == summaries[0] for item in summaries)


def test_weighted_field_statistics_broadcasts_global_validation_failure():
    if MPI.COMM_WORLD.size != 2:
        pytest.skip("weighted-statistics fixture requires exactly two MPI ranks")

    with pytest.raises(ValueError, match="positive total weight"):
        results.weighted_field_statistics(
            [float(MPI.COMM_WORLD.rank)],
            [0.0],
            location="quadrature_points",
            representation="raw_constitutive_values",
            comm=MPI.COMM_WORLD,
        )


def test_quadrature_field_statistics_exclude_ghost_cells_and_preserve_volume():
    if MPI.COMM_WORLD.size != 2:
        pytest.skip("quadrature-statistics fixture requires exactly two MPI ranks")

    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 1.0),
        (4, 3),
        comm=MPI.COMM_WORLD,
        cell_type="triangle",
    )
    field = constitutive.QuadratureField.create(
        domain,
        name="X_COORDINATE",
        degree=2,
    )
    cell_map = domain.topology.index_map(domain.topology.dim)
    cells = np.arange(
        int(cell_map.size_local + cell_map.num_ghosts), dtype=np.int32
    )
    coordinates = np.asarray(
        fem.Expression(ufl.SpatialCoordinate(domain)[0], field.points).eval(
            domain, cells
        ),
        dtype=float,
    ).reshape(-1)
    field.assign(coordinates)

    statistics = field.weighted_statistics(quantiles=(0.5,))

    assert statistics.total_weight == pytest.approx(1.0)
    assert statistics.mean == pytest.approx(0.5)
    summaries = MPI.COMM_WORLD.allgather(statistics.summary())
    assert all(item == summaries[0] for item in summaries)


def test_raw_integration_point_output_is_partition_independent(tmp_path):
    if MPI.COMM_WORLD.size != 2:
        pytest.skip("portable integration-point fixture requires two MPI ranks")

    domain = mesh.rectangle(
        (0.0, 0.0),
        (2.0, 1.0),
        (5, 3),
        comm=MPI.COMM_WORLD,
        cell_type="triangle",
    )
    field = constitutive.QuadratureField.create(
        domain,
        name="PEEQ",
        degree=2,
    )
    cell_map = domain.topology.index_map(domain.topology.dim)
    visible = int(cell_map.size_local + cell_map.num_ghosts)
    cells = np.arange(visible, dtype=np.int32)
    coordinates = np.asarray(
        fem.Expression(ufl.SpatialCoordinate(domain), field.points).eval(
            domain, cells
        ),
        dtype=float,
    ).reshape((-1, 2))
    field.assign(coordinates[:, 0] + 2.0 * coordinates[:, 1])
    simulation = results.SimulationResult("parallel-quadrature")
    simulation.add_field(
        "PEEQ",
        field.function,
        unit="1",
        location="quadrature_points",
        processing={"representation": "quadrature_values"},
        sampling=field,
    )

    artifact = results.write_integration_point_fields(
        simulation,
        tmp_path / "parallel-integration-points.h5",
    )

    assert artifact.cell_count == 30
    if MPI.COMM_WORLD.rank == 0:
        restored = results.read_integration_point_fields(artifact.hdf5)
        rule = restored["rules"][0]
        assert len(rule["cell_id"]) == 30
        assert np.unique(rule["cell_id"]).size == 30
        np.testing.assert_allclose(
            rule["fields"]["PEEQ"],
            rule["coordinates"][..., 0]
            + 2.0 * rule["coordinates"][..., 1],
        )
        assert np.sum(rule["physical_weights"]) == pytest.approx(2.0)


def test_point_sampling_rejects_rank_inconsistent_requests():
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed point sampling requires at least two MPI ranks")

    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 1.0),
        (2, 2),
        comm=MPI.COMM_WORLD,
        cell_type="triangle",
    )
    V = fem.functionspace(domain, ("Lagrange", 1))
    field = fem.Function(V, name="rank_safe")
    field.interpolate(lambda x: x[0])
    point = ((0.25 + 0.1 * MPI.COMM_WORLD.rank, 0.5),)

    with pytest.raises(ValueError, match="identical coordinates"):
        results.sample_points(field, point)


def test_observation_grid_is_identical_across_mesh_partitions(tmp_path):
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed observation sampling requires at least two MPI ranks")

    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 1.0),
        (6, 6),
        comm=MPI.COMM_WORLD,
        cell_type="triangle",
    )
    V = fem.functionspace(domain, ("Lagrange", 1))
    field = fem.Function(V, name="temperature")
    field.interpolate(lambda x: 300.0 + x[0] + 2.0 * x[1])
    field.x.scatter_forward()
    grid = surrogates.regular_grid(
        bounds=((0.0, 1.0), (0.0, 1.0)),
        shape=(5, 4),
    )

    sample = datasets.fem_observation_sample(field, grid, unit="K")

    expected = 300.0 + grid.axes[0][:, None] + 2.0 * grid.axes[1][None, :]
    np.testing.assert_allclose(sample.values, expected, atol=1.0e-13)
    assert sample.mask is None
    digests = MPI.COMM_WORLD.allgather(sample.values.tobytes())
    assert all(item == digests[0] for item in digests)
    root = str(tmp_path) if MPI.COMM_WORLD.rank == 0 else None
    root = MPI.COMM_WORLD.bcast(root, root=0)
    output = sample.write(Path(root) / "observation.npz")
    if MPI.COMM_WORLD.rank == 0:
        assert output.is_file()


def test_small_strain_projection_is_distributed_and_partition_safe():
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed projection requires at least two MPI ranks")

    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 0.25),
        (6, 2),
        comm=MPI.COMM_WORLD,
        cell_type="triangle",
    )
    displacement = fields.displacement(domain).value
    displacement.interpolate(lambda x: np.vstack((0.01 * x[0], -0.002 * x[1])))
    material = constitutive.isotropic_elastic(
        young=200.0e9,
        poisson=0.3,
        density=7800.0,
    )
    study = studies.linear_static(
        physics="solid_mechanics",
        dimension=2,
        assumption="plane_stress",
    )

    stress, strain = results.small_strain_cell_fields(
        displacement,
        material,
        study=study,
        variables=("S", "E"),
    )

    np.testing.assert_allclose(
        results.average(strain, measure=ufl.dx(domain=domain)),
        np.diag([0.01, -0.002]),
        rtol=1.0e-12,
        atol=1.0e-14,
    )
    assert stress.name == "S"


def test_parallel_paraview_series_has_one_dataset_with_point_and_cell_fields(tmp_path):
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("collective ParaView output requires at least two MPI ranks")
    root = str(tmp_path) if MPI.COMM_WORLD.rank == 0 else None
    root = MPI.COMM_WORLD.bcast(root, root=0)
    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 0.25),
        (4, 2),
        comm=MPI.COMM_WORLD,
        cell_type="triangle",
    )
    displacement = fields.displacement(domain).value
    displacement.interpolate(lambda x: np.vstack((0.01 * x[0], 0.0 * x[1])))
    stress = fem.Function(fem.functionspace(domain, ("DG", 0)), name="MISES")
    stress.x.array[:] = 10.0
    output = results.write_parallel_vtk_series(
        Path(root) / "mixed_parallel.pvd",
        (SimpleNamespace(solution=displacement, load_factor=1.0),),
        ((stress,),),
    )
    MPI.COMM_WORLD.barrier()

    if MPI.COMM_WORLD.rank == 0:
        datasets_xml = ET.parse(output).findall(".//DataSet")
        assert len(datasets_xml) == 1
        parallel_grid = output.parent / datasets_xml[0].attrib["file"]
        tree = ET.parse(parallel_grid)
        displacement_array = tree.find(
            ".//PPointData/PDataArray[@Name='Displacement']"
        )
        assert displacement_array is not None
        assert displacement_array.attrib["NumberOfComponents"] == "3"
        assert tree.find(".//PCellData/PDataArray[@Name='MISES']") is not None


def test_parallel_result_field_aliases_must_agree_before_output(tmp_path):
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("collective field aliases require at least two MPI ranks")
    root = Path(comm.bcast(str(tmp_path) if comm.rank == 0 else None, root=0))
    domain = mesh.rectangle((0., 0.), (1., 1.), (2, 2), comm=comm)
    result = results.SimulationResult("heat")
    temperature = fields.temperature(domain, degree=2)
    result.add_field("Temperature", temperature, unit="K")
    temperature.value.name = f"T_{comm.rank}"
    with pytest.raises(ValueError, match="MPI output field names differ"):
        results.write_result_fields(result, root / "bad.xdmf")
    assert not (root / "bad.xdmf").exists()
    temperature.value.name = "T_flux"
    files = results.write_result_fields(result, root / "heat.xdmf")
    assert files.summary()["field_aliases"] == {"Temperature": "T_flux"}
    comm.barrier()
    assert ET.parse(files.xdmf).find(".//Attribute[@Name='T_flux']") is not None
    frame = ET.parse(files.paraview).find(".//DataSet")
    assert ET.parse(root / frame.attrib["file"]).find(".//PDataArray[@Name='T_flux']") is not None


def test_named_boundary_reaction_and_static_result_are_distributed(tmp_path):
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed reaction extraction requires at least two MPI ranks")

    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 0.2),
        (8, 2),
        comm=MPI.COMM_WORLD,
        cell_type="triangle",
    )
    model = models.create(
        study=studies.linear_static(
            physics="solid_mechanics",
            dimension=2,
            assumption="plane_stress",
        ),
        mesh=domain,
    )
    displacement = model.field(fields.displacement(domain))
    model.material(
        constitutive.isotropic_elastic(
            young=1.0e3,
            poisson=0.0,
            density=1.0,
        )
    )
    left_geometry = mesh.face(domain, axis="x", value=0.0, name="left", tag=1)
    bottom_geometry = mesh.face(domain, axis="y", value=0.0, name="bottom", tag=2)
    right_geometry = mesh.face(domain, axis="x", value=1.0, name="right", tag=3)
    left = mesh.tagged_boundary_region(
        domain, left_geometry.facet_tags, tag=1, name="left"
    )
    bottom = mesh.tagged_boundary_region(
        domain, bottom_geometry.facet_tags, tag=2, name="bottom"
    )
    right = mesh.tagged_boundary_region(
        domain, right_geometry.facet_tags, tag=3, name="right"
    )
    model.fix(displacement, on=left, component=0, value=0.0)
    model.fix(displacement, on=bottom, component=1, value=0.0)
    model.traction((1.0, 0.0), on=right)

    boundary_evidence = model.audit_boundaries(strict=True)
    assert boundary_evidence["left"]["measure"] == pytest.approx(0.2)
    assert boundary_evidence["right"]["measure"] == pytest.approx(0.2)
    assert boundary_evidence["bottom"]["measure"] == pytest.approx(1.0)

    step = model.step(target=displacement)
    root = str(tmp_path) if MPI.COMM_WORLD.rank == 0 else None
    root = MPI.COMM_WORLD.bcast(root, root=0)
    simulation = step.solve_result(output=Path(root) / "static_result.xdmf")

    assert results.reaction_resultant(
        step.problem,
        on=left,
        component=0,
    ) == pytest.approx(-0.2)
    np.testing.assert_allclose(
        simulation.quantities["external_force_resultant"].value,
        [0.2, 0.0],
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        simulation.quantities["reaction_force_resultant"].value,
        [-0.2, 0.0],
        atol=1.0e-11,
    )
    assert simulation.quantities["relative_force_balance_error"].value < 1.0e-10
    assert {"S", "E", "MISES"} <= set(simulation.fields)
    assert "SENER" not in simulation.fields
    assert simulation.artifacts["fields_paraview"].is_file()
    assert simulation.metadata["field_output"]["layout"] == (
        "scientific_xdmf_plus_single_paraview_dataset"
    )
    assert simulation.metadata["field_output"][
        "recommended_visualization_artifact"
    ].endswith(".pvd")
    assert simulation.metadata["field_output"][
        "visualization_requires_extract_block"
    ] is False
    assert simulation.metadata["field_output"][
        "scientific_xdmf_layout"
    ] == "collective_grid_per_field"
    if MPI.COMM_WORLD.rank == 0:
        datasets_xml = ET.parse(
            simulation.artifacts["fields_paraview"]
        ).findall(".//DataSet")
        assert len(datasets_xml) == 1
