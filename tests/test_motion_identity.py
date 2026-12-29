# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""A node label and a coordinate alone cannot distinguish two traces of a seam."""

import json

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import constitutive, fields, mesh, models, results, studies
from agentfem.mesh.abaqus import AbaqusNodeTable


# Two disconnected triangles touch at their origins. Only the first is loaded.
XY = np.array([[0., 0.], [1., 0.], [0., 1.], [0., 0.], [-1., 0.], [0., -1.]])


def _origin(*, other=False):
    labels = np.arange(101, 107)
    if other:
        labels[0], labels[3] = 104, 101
    return mesh.nodal_selection(labels=[101], source=AbaqusNodeTable(labels, XY))


def _motion(*, other=False):
    return results.dynamic_history("sensor", nodes=_origin(other=other),
                                   variables=("U",), dimension=2)[:1]


def _step():
    domain = mesh.from_arrays(cells=[[0, 1, 2], [3, 4, 5]], coordinates=XY,
                              cell_type="triangle", comm=MPI.COMM_SELF)
    model = models.create(mesh=domain, study=studies.dynamic_solid(
        dimension=2, assumption="plane_stress", method="explicit"))
    u = model.field(fields.displacement(domain, degree=1))
    model.material(constitutive.isotropic_elastic(young=100., poisson=.25, density=1.))
    model.nodal_force((1., 0.), nodes=_origin())
    return model.step(target=u, dt=.001, steps=4, progress=False)


@pytest.mark.parametrize("portable", [False, True])
def test_motion_restart_keeps_the_same_side_of_a_seam(tmp_path, portable):
    original = _step()
    original.run(history=_motion(), until_step=2)
    path = original.save_checkpoint(tmp_path / "seam", portable=portable)
    resumed = _step()
    resumed.load_checkpoint(path)
    with pytest.raises(RuntimeError, match=r"checkpoint history 'sensor.U1'"):
        resumed.solve_result(history=_motion(other=True))
    assert resumed.completed_steps == 2
    actual = resumed.solve_result(history=_motion())
    expected = original.solve_result().histories["sensor.U1"]
    assert expected.values[-1] > 0.
    np.testing.assert_allclose(actual.histories["sensor.U1"].values, expected.values)
    assert actual.metadata["transient"]["history_requests"][0]["source_rows"] == [0]


@pytest.mark.parametrize("has_selection", [False, True])
def test_legacy_checkpoint_cannot_prove_the_sensor_node(tmp_path, has_selection):
    original = _step()
    original.run(history=_motion(), until_step=2)
    path = original.save_checkpoint(tmp_path / "old")
    data = json.loads(path.read_text())
    if has_selection:
        data["history_selection"]["channels"]["sensor.U1"].pop("source_rows", None)
    else:
        del data["history_selection"]
    path.write_text(json.dumps(data))
    resumed = _step()
    resumed.load_checkpoint(path)
    with pytest.raises(RuntimeError, match=r"sensor.U1.*source_rows"):
        resumed.solve_result(history=_motion())
    assert resumed.completed_steps == 2
