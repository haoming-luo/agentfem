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
