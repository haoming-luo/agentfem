# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent constrained Kelvin cylinder/strip checks, including revolution weight."""
import numpy as np
import pytest
from mpi4py import MPI
from agentfem import fields, mesh, models, results, steps, studies
from test_small_strain_physical_time import KelvinVoigtMaterial

pytestmark = pytest.mark.skipif(MPI.COMM_WORLD.size != 1, reason="serial physical time")


def ramp(mode, duration):
    domain = mesh.rectangle((0., 0.), (2., 1.), (2, 2))
    model = models.create(mesh=domain, study=studies.static_solid(
        dimension=2, assumption=mode, nonlinear=True))
    u = model.field(fields.displacement(domain))
    material = KelvinVoigtMaterial()
    if mode != "axisymmetric":
        material.reduced_kinematics = mode
    model.material(material)
    for axis, comp, end in (("x", 0, 2.), ("y", 1, 1.)):
        for x in (0., end):
            model.fix(u, on=mesh.face(domain, axis=axis, value=x),
                      component=comp, value=.002 if comp and x else 0.)
    return model.step(target=u, duration=duration, incrementation=steps.fixed(4),
                      material_points=(results.material_point("test", cell=0),),
                      progress=False)


@pytest.mark.parametrize("mode", ["plane_strain", "axisymmetric"])
@pytest.mark.parametrize("duration", [1., 3.])
def test_physical_time_and_full_reaction(mode, duration):
    step = ramp(mode, duration)
    out = step.solve_result()
    axial = 2 if mode == "axisymmetric" else 1
    area = 4*np.pi if mode == "axisymmetric" else 2.
    expected = 2 + (200 + 40/duration)*.002*2/3
    np.testing.assert_allclose(out.histories["test.AGE"].values, np.arange(1,5)*duration/4)
    np.testing.assert_allclose(out.histories["test.S"].values[-1,axial,axial], expected)
    rf = step.reaction_field()
    top = np.isclose(rf.function_space.tabulate_dof_coordinates()[:,1], 1.)
    assert rf.x.array.reshape(-1,2)[top,1].sum() == pytest.approx(area*expected)


def test_axisymmetric_checkpoint_restart_and_layout_guard(tmp_path):
    step = ramp("axisymmetric", 2.)
    step.solve(until=.5)
    path = step.save_checkpoint(tmp_path/"resume")
    other = ramp("plane_strain", 2.)
    with pytest.raises(ValueError, match="identity"):
        other.load_checkpoint(path)
    again = ramp("axisymmetric", 2.)
    again.load_checkpoint(path)
    restarted = again.solve_result()
    fresh = ramp("axisymmetric", 2.).solve_result()
    for name in ("test.S", "test.AGE", "test.E"):
        np.testing.assert_allclose(restarted.histories[name].values,
                                   fresh.histories[name].values, atol=1.e-12)
