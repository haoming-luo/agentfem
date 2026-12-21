"""Local travel, committed observations and independent frame/checkpoint cadence."""
import pytest
from agentfem import amplitudes, results


class State:
    def write_accepted_fields(self, write, *, section_fields):
        write(self.accepted_time)
        return {"S": section_fields["S"]}


def test_restart_preserves_physical_cadence_and_explicit_stop():
    path = amplitudes.UniformPath(start=17., extent=70., increment=.125)
    assert path.end == 577
    assert path.remaining(576.) == 1
    assert path.remaining(577.) == 0
    assert path.remaining(18., until=1.125) == 8
    state = State()
    written, saved = [], []
    frames = results.AcceptedFields(written.append, section_fields={"S": [1, 5]})
    record = frames.on_path(path, every=.5, until=1.125, checkpoint_every=.75,
                            checkpoint=lambda state, mm: saved.append(mm))
    for tick in range(19, 27):
        state.accepted_time = tick
        record(state, 0.)
    assert written == frames.times == [21, 25, 26]
    assert saved == [.75, 1.125]
    assert frames.processing == {"S": [1, 5]}
    state.accepted_time += 1
    with pytest.raises(ValueError):
        record(state, 0.)
    assert written == [21, 25, 26]


def test_uniform_path_bad_stops_and_off_grid_restarts():
    path = amplitudes.UniformPath(start=2., extent=.3, increment=.1)
    assert path.travel(5.) == .3
    for stop in (0., .1, .15, .4, float("nan")):
        with pytest.raises(ValueError):
            path.remaining(3., until=stop)
    for time in (1., 6., 2.1, float("inf")):
        with pytest.raises(ValueError):
            path.remaining(time)
    for step in (0., -1., .11, True, float("nan")):
        with pytest.raises(ValueError):
            amplitudes.UniformPath(start=2., extent=.3, increment=step)
    with pytest.raises(ValueError):
        results.AcceptedFields(print).on_path(path, every=.1, checkpoint_every=.1)


def test_station_paths_are_portable_and_do_not_round_neighbors(tmp_path):
    from pathlib import Path
    from agentfem import project
    from types import SimpleNamespace

    run = project.current_run(project_root=tmp_path)
    inputs = tmp_path / "case.py"
    inputs.write_text("E = 1000")
    def plan():
        return project.StationCheckpoints(run, inputs=[inputs], directory="states",
                                          coordinate="load", filename="state.json")

    def save(path, *, path_identity):
        path.write_text(path_identity)

    def load(path, *, path_identity):
        if Path(path).read_text() != path_identity:
            raise ValueError("Input changed")

    state = SimpleNamespace(load=load, save=save)
    checkpoints = plan()
    for station in (1., 1.0000001, 1.0000002):
        checkpoints.save(state, station)
    directory = run.output_directory / "states"
    assert len(list(directory.glob("*/state.json"))) == 3
    checkpoints.load(state, directory / "load-1")
    checkpoints.load(state, directory / "load-1/state.json")
    inputs.write_text("E = 2000")
    with pytest.raises(ValueError, match="Input changed"):
        plan().load(state, directory / "load-1")
    with pytest.raises(ValueError):
        checkpoints.save(state, float("nan"))


@pytest.mark.parametrize("provider_facts", [True, False])
def test_on_path_carries_only_declared_checkpoint_records(tmp_path, provider_facts):
    from agentfem import project
    from agentfem import _checkpoint_payloads

    run = project.current_run(project_root=tmp_path)
    inputs = tmp_path / "case.py"
    inputs.write_text("E = 1000")
    checkpoints = project.StationCheckpoints(run, inputs=[inputs], directory="states",
                                             coordinate="load", filename="state.json")

    class SavedState(State):
        def save(self, path, *, path_identity):
            path.write_text(path_identity)
            if provider_facts:
                return _checkpoint_payloads.SavedState(path, "test", "load", self.accepted_time, {})
            return results.CheckpointRecord("state", path, "test", "load",
                                            "accepted_time", self.accepted_time)

    state = SavedState()
    frames = results.AcceptedFields(lambda _: None, section_fields={"S": [1]})
    path = amplitudes.UniformPath(start=0., extent=1., increment=.25)
    accepted = frames.on_path(path, every=1., checkpoint=checkpoints.save, checkpoint_every=.5)
    for tick in range(1, 5):
        state.accepted_time = tick
        accepted(state, 0.)
    assert frames.times == [4]
    assert [(s.name, s.coordinate_value) for s in frames.checkpoints] == [
        ("load-0.5", .5), ("load-1", 1.)]
    assert all(s.coordinate_name == "load" and s.path.is_file() for s in frames.checkpoints)


def test_shell_series_does_not_publish_on_interruption(tmp_path):
    result = results.SimulationResult("interrupted")
    path = tmp_path / "fields.xdmf"
    with pytest.raises(RuntimeError, match="interrupted"):
        with results.AcceptedFields.shell_series(result, path, length_unit="mm"):
            raise RuntimeError("interrupted")
    assert not result.artifacts and not result.fields and not path.exists()


def test_deformed_paths_use_reference_coordinates_and_order(tmp_path):
    from mpi4py import MPI
    import numpy as np
    from agentfem import fields, mesh

    comm = MPI.COMM_WORLD
    domain = mesh.rectangle((0., 0.), (2., 1.), (4, 2), comm=comm)
    u = fields.displacement(domain).value
    u.interpolate(lambda x: np.array([x[1], 2*x[0]]))
    u.x.scatter_forward()
    options = dict(paths=[((0., 0.), (2., 0.)), ((2., 1.), (0., 1.))],
                   count=3, reference_axes="xy", current_axes="yx")
    path = tmp_path / "profile.csv"
    results.export_deformed_paths(u, path, **options)
    if comm.rank == 0:
        assert path.read_text().splitlines()[0] == "reference_x,reference_y,y,x"
        data = np.loadtxt(path, delimiter=",", skiprows=1)
        np.testing.assert_allclose(data[:, 0], [0, 1, 2, 2, 1, 0], atol=1e-12)
        np.testing.assert_allclose(data[:, 2], data[:, 1]+2*data[:, 0], atol=1e-12)
        np.testing.assert_allclose(data[:, 3], data[:, 0]+data[:, 1], atol=1e-12)
    with pytest.raises((RuntimeError, ValueError), match="distinct"):
        results.export_deformed_paths(u, path, **dict(options, current_axes="yy"))
    if comm.size > 1:
        with pytest.raises(ValueError, match="same paths"):
            results.export_deformed_paths(u, path, **dict(options, paths=options["paths"][:1+comm.rank]))


def test_contact_summary_keeps_existing_work():
    from types import SimpleNamespace
    result = results.SimulationResult("tools")
    result.add_quantity("top_work", 7., unit="J")
    with pytest.raises(ValueError, match="already"):
        results.record_contact(result, SimpleNamespace(), ("top",), work_unit="J")
    assert result.quantity("top_work") == 7.
