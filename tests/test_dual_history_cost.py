# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Cost and ownership of accepted constraint reaction histories."""

from copy import copy
from dataclasses import asdict

import numpy as np
import pytest

from agentfem.constraints import constraint_dual
from agentfem.constraints.affine import AffineConstraintDualHistory
from agentfem.constraints.history import ConstraintDualHistory


@pytest.fixture(params=[ConstraintDualHistory, AffineConstraintDualHistory])
def history(request):
    return request.param()


def append(history, factor, width=1):
    dual = constraint_dual(
        "support", force=[factor] * width, coordinate=[factor] * width, resultant=[factor, 0.0],
    )
    if isinstance(history, AffineConstraintDualHistory):
        history.append(factor, dual)
    else:
        history.append(factor, [dual])


def force(station):
    return (station if "force" in station else station["duals"][0])["force"]


def test_owned_history_only_validates_a_bounded_tail(history, monkeypatch):
    validated = history._validated
    visits = []

    def count(records, **kwargs):
        visits.append(len(records))
        return validated(records, **kwargs)

    monkeypatch.setattr(history, "_validated", count)
    append(history, 0.0)
    for index in range(1, 101):
        saved = history._savepoint()
        append(history, index / 100)
        if index == 50:
            history._restore_savepoint(saved)
            append(history, index / 100)
    assert sum(visits) <= 2 * 102
    np.testing.assert_array_equal(history.factors, np.arange(101) / 100)
    with pytest.raises(ValueError, match="101"):
        append(history, 1.0)
    with pytest.raises(ValueError, match="layout"):
        append(history, 1.1, width=2)
    assert len(history.factors) == 101


@pytest.mark.parametrize("exposure", ["before", "during", "constructor", "assignment", "copy"])
def test_public_alias_never_bypasses_validation_or_rollback(history, exposure):
    append(history, 0.0)
    append(history, 0.5)
    snapshot = history.snapshot_runtime_state()
    checkpoint = history.checkpoint_state()
    if exposure == "constructor":
        alias = history.snapshot_runtime_state()
        history = type(history)(records=alias)
    elif exposure == "assignment":
        alias = history.snapshot_runtime_state()
        history.records = alias
    elif exposure == "copy":
        alias = copy(history).records
    elif exposure == "before":
        alias = history.records
    saved = history._savepoint()
    append(history, 0.75)
    if exposure == "during":
        alias = history.records  # First access by an observer after capture.
    assert history.records is alias and len(alias) == 3
    force(alias[0])[0] = np.nan
    with pytest.raises(ValueError):
        append(history, 1.0)
    for capture in (history.snapshot_runtime_state, history.checkpoint_state, history._savepoint):
        with pytest.raises(ValueError):
            capture()
    history._restore_savepoint(saved)
    assert history.records is alias and alias == snapshot == checkpoint["records"]
    force(alias[0])[0] = 2.0
    append(history, 1.0)
    assert force(alias[0])[0] == 2.0
    assert force(snapshot[0])[0] == force(checkpoint["records"][0])[0] == 0.0
    history.restore_checkpoint_state(checkpoint, accepted_factor=0.5)
    assert history.records is alias and asdict(history) == {"records": snapshot}


def test_replacement_preserves_earlier_private_savepoint(history):
    append(history, 0.0)
    saved = history._savepoint()
    history.clear()
    append(history, 0.25)
    history.restore_runtime_state([])
    history._restore_savepoint(saved)
    assert history.factors.tolist() == [0.0]
