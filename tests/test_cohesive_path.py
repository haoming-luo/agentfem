"""Independent state/work checks for the public cohesive path utility."""
from types import SimpleNamespace

import pytest

from agentfem.cohesive_path import MonotonicCohesivePath


class Equilibrium:
    def __init__(self):
        self.last_info = None
        self.failure = None

    def __call__(self, *, load, branch, cycle):
        assert (branch, cycle) == ("monotonic", 0)
        self.last_info = SimpleNamespace(converged=self.failure is None)
        if self.failure == "exception":
            raise RuntimeError("nonconvergence")
        return dict(converged=self.failure is None, reaction=-2 * load,
                    bulk_strain_energy=load ** 2)


class Cohesive:
    def __init__(self):
        self.dissipation = 10.0
        self.commits = 0

    def begin(self):
        return SimpleNamespace(stored_energy=0.0, dissipated_energy=self.dissipation)

    def commit(self):
        self.commits += 1


def test_work_and_dissipation_advance_only_on_accepted_states():
    eq, state = Equilibrium(), Cohesive()
    path = MonotonicCohesivePath(eq, state, state, observe=lambda _: {"tip": 2.0})
    assert path.try_accept(0)["dissipated"] == 0
    first = path.try_accept(1)
    assert first["tip"] == 2
    assert path.external_work == 1
    for failure in ("result", "exception"):
        eq.failure = failure
        assert path.try_accept(2) is None
        assert (path.coordinate, path.external_work, state.commits) == (1, 1, 2)
    eq.failure = None
    state.dissipation = 10.25
    last = path.try_accept(2)
    assert last["dissipated"] == 0.25
    assert (path.external_work, path.coordinate, state.commits) == (4, 2, 3)
    with pytest.raises(ValueError, match="nondecreasing"):
        path.try_accept(1)


def test_observation_failure_does_not_commit_or_update_ledger():
    eq, state = Equilibrium(), Cohesive()
    path = MonotonicCohesivePath(eq, state, state, observe=lambda _: {"reaction": 123})
    with pytest.raises(ValueError, match="overwrite"):
        path.try_accept(1)
    assert (path.coordinate, path.external_work, state.commits) == (0, 0, 0)


def test_programming_errors_are_not_misclassified_as_cutbacks():
    class Broken:
        last_info = None

        def __call__(self, **kwargs):
            raise RuntimeError("invalid assembly")

    state = Cohesive()
    path = MonotonicCohesivePath(Broken(), state, state, observe=lambda _: {})
    with pytest.raises(RuntimeError, match="invalid assembly"):
        path.try_accept(1)


def test_damage_observer_distinguishes_precrack_and_partial_failure():
    import numpy as np
    from agentfem import fracture

    damage = np.array([[1., 1.], [.25, .5], [1.e-10, 0.], [1.-1.e-8, .8]])
    before = damage.copy()
    lengths = fracture.damage_lengths(damage, facet_length=.5, onset=1.e-10, failure=1.-1.e-8)
    assert lengths["damaged_length"] == 1.5
    assert lengths["failed_length"] == 1.
    assert lengths["process_length"] == .5
    mix = np.array([[0., 0.], [0., 1.], [0., 0.], [1., 1.]])
    mask = [True, False, False, False]
    fraction = fracture.damage_weighted_mode_ii(damage, mix, precrack=mask)
    assert fraction == pytest.approx((.5+1.-1.e-8+.8)/damage[1:].sum(), abs=1.e-14)
    assert fracture.damage_weighted_mode_ii(damage, mix, precrack=[True]*4) == 0.
    with pytest.raises(ValueError):
        fracture.damage_weighted_mode_ii(damage, mix[:, :1], precrack=mask)
    np.testing.assert_array_equal(damage, before)


@pytest.mark.parametrize("damage", [[[float("nan")]], [[1., 0.], [0.]], [[]], [1.]])
def test_damage_measurement_rejects_invalid_point_layout(damage):
    from agentfem import fracture

    with pytest.raises(ValueError):
        fracture.damage_lengths(damage, facet_length=1., onset=0., failure=1.)
