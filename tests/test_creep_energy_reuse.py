# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Energy scratch reuse must not cache numerical state or geometry."""

import numpy as np
import pytest

from test_creep_prescribed_trial import make_step


@pytest.mark.parametrize("family", ["power", "sinh", "joint"])
def test_reused_and_fresh_integrals_have_identical_accepted_histories(family):
    reused = make_step(family)
    reused.solve(until=1.)
    identities = {key: id(value) for key, value in reused._energy_integrals.items()}
    reused.solve()
    assert identities == {key: id(value) for key, value in reused._energy_integrals.items()}
    fresh = make_step(family)
    original = fresh._integrate_energy

    def without_reuse(values, **kwargs):
        fresh._energy_integrals.clear()
        return original(values, **kwargs)

    fresh._integrate_energy = without_reuse
    fresh.solve(until=1.)
    fresh.solve()
    assert reused.energy_history == fresh.energy_history
    np.testing.assert_array_equal(reused.solution.x.array, fresh.solution.x.array)
    for key, value in reused.state.snapshot().items():
        np.testing.assert_array_equal(value, fresh.state.snapshot()[key])


def test_scalar_integral_reuses_form_but_reads_current_values_and_geometry():
    step = make_step("power")
    values = np.ones(step.state.creep_strain.values.shape[0])
    assert step._integrate_energy(values) == pytest.approx(1.)
    scratch, integral = step._energy_integrals[False]
    assert step._integrate_energy(values * 3.) == pytest.approx(3.)
    step.state.domain.geometry.x[:, 0] *= 2.
    assert step._integrate_energy(values * 5.) == pytest.approx(10.)
    assert step._energy_integrals[False][0] is scratch
    assert step._energy_integrals[False][1] is integral
