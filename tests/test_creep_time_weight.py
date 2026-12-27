# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Time integration under imposed equivalent stress and planar simple shear."""
from dataclasses import replace

import numpy as np
import pytest

from agentfem import constitutive


@pytest.mark.parametrize("power", [-.8, 0., .3])
@pytest.mark.parametrize("activation", [0., .25])
@pytest.mark.parametrize("arrhenius", [False, True])
def test_exact_temporal_factor_and_tangent(power, activation, arrhenius):
    law = constitutive.isotropic_arrhenius_power_law if arrhenius else constitutive.isotropic_power_law
    options = dict(reference_temperature=400., activation_energy=25000.) if arrhenius else {}
    temperature = dict(temperature=400.) if arrhenius else {}
    mat = law(young=200000., poisson=.3, density=1., coefficient=1.e-5,
              reference_stress=80., reference_time=3., stress_exponent=3.,
              time_exponent=power, activation_time=activation, time_integration="integrated", **options)
    assert mat.as_dict()["time_integration"] == "integrated"
    assert "time_integration" not in replace(mat, time_integration="endpoint").as_dict()
    # Prescribe a known returned equivalent stress, independently reconstruct the trial strain.
    inc = 1.e-5 * (2.**(1+power)-activation**(1+power)) / ((1+power) * 3.**power)
    eps = np.diag([1., -.5, -.5]) * (80./(3.*mat.shear_modulus) + inc)
    update = mat.update(eps, time_start=0., time_end=2., **temperature)
    assert update.equivalent_increment == pytest.approx(inc, rel=1.e-9, abs=0.)
    batch = mat.update_many(eps[None], time_start=0., time_end=2.,
        creep_strain=np.zeros((1,3,3)), equivalent_creep_strain=[0.],
        temperature_values=[400.] if arrhenius else None)
    np.testing.assert_allclose(batch.stress[0], update.stress, rtol=1.e-11)
    np.testing.assert_allclose(batch.algorithmic_tangent[0], update.algorithmic_tangent, rtol=1.e-11)
    d = np.array([[1., .1, .2],[.1, -.3, 0.],[.2, 0., .5]])
    h = 1.e-9
    plus, minus = [mat.update(eps+sign*h*d, time_start=0., time_end=2., **temperature).stress
                   for sign in (1, -1)]
    np.testing.assert_allclose((plus-minus)/(2*h), np.einsum("ijkl,kl->ij",update.algorithmic_tangent,d),
                               rtol=1.e-7, atol=1.e-6)


def test_plane_strain_creep_held_shear_and_reversal():
    from mpi4py import MPI
    from agentfem import amplitudes, fields, mesh, models, steps, studies
    domain = mesh.rectangle((0.,0.),(1.,1.),(1,1),cell_type="quadrilateral",comm=MPI.COMM_SELF)
    model = models.create(study=studies.creep_solid(dimension=2,assumption="plane_strain"),mesh=domain)
    u = model.field(fields.displacement(domain,degree=1))
    law = constitutive.isotropic_power_law(young=200000.,poisson=.3,density=1.,
        coefficient=1.e-5,reference_stress=100.,stress_exponent=3.,time_exponent=.5,
        time_integration="integrated")
    model.material(law)
    model.fix(u,location=lambda x:np.full(x.shape[1],True),component=1)
    model.fix(u,on=mesh.face(domain,axis="y",value=0.,tag=1),component=0)
    model.traction((50.,0.),on=mesh.face(domain,axis="y",value=1.,tag=2))
    step = model.step(target=u,duration=2.,progress=False,
        amplitude=amplitudes.tabular([0.,1.,2.],[1.,1.,-1.]),incrementation=steps.at(.5,1.))
    expected = 0.
    for time,sign in [(1.,1.),(2.,-1.)]:
        step.solve(until=time)
        expected += sign*np.sqrt(3.)*1.e-5*(.5*np.sqrt(3.))**3*(time**1.5-(time-1.)**1.5)/1.5
        assert 2.*step.state.creep_strain.values[:,0,1].mean() == pytest.approx(expected,rel=1.e-7)
        assert step.state.stress.values[:,0,1].mean() == pytest.approx(sign*50.,rel=1.e-7)
        np.testing.assert_allclose(step.state.stress.values[:,2,2], 0., atol=1.e-7)


def _confined_axial(dimension, *, mode="integrated", assumption="plane_strain"):
    from mpi4py import MPI
    from agentfem import fields, mesh, models, steps, studies

    if dimension == 2:
        g = mesh.rectangle((0., 0.), (1., 1.), (1, 1),
                           cell_type="quadrilateral", comm=MPI.COMM_SELF)
        study = studies.creep_solid(dimension=2, assumption=assumption)
    else:
        g = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1),
                        cell_type="hexahedron", comm=MPI.COMM_SELF)
        study = studies.creep_solid()
    m = models.create(study=study, mesh=g)
    u = m.field(fields.displacement(g, degree=1))
    m.material(constitutive.isotropic_power_law(
        young=200000., poisson=.3, density=1., coefficient=1.e-5,
        reference_stress=100., stress_exponent=3., time_exponent=-.4,
        time_integration=mode,
    ))
    for component in range(1, dimension):
        m.fix(u, location=lambda x: np.full(x.shape[1], True), component=component)
    m.fix(u, on=mesh.face(g, axis="x", value=0.), component=0)
    m.traction((100.,) + (0.,) * (dimension - 1), on=mesh.face(g, axis="x", value=1.))
    return m.step(target=u, duration=1., progress=False,
                  incrementation=steps.at(.5, 1.))


def test_plane_strain_restart_and_confined_out_of_plane_stress(tmp_path):
    slab = _confined_axial(3)
    slab.solve()
    plane = _confined_axial(2)
    plane.solve(until=.5)
    assert np.all(np.isfinite(plane.state.stress.values))
    held = plane.state.stress.values
    assert plane._creep_strain_error_estimate(
        held, held, time_start=0., time_end=.5,
    ) == 0.
    path = plane.save_checkpoint(tmp_path / "held.npz")
    resumed = _confined_axial(2)
    resumed.load_checkpoint(path)
    resumed.solve()
    assert resumed.state.stress.values[:, 2, 2].min() > 0.
    for name in ("stress", "creep_strain", "equivalent_creep_strain"):
        a = getattr(resumed.state, name).values.mean(axis=0)
        b = getattr(slab.state, name).values.mean(axis=0)
        np.testing.assert_allclose(a, b, rtol=1.e-8, atol=1.e-11)
    with pytest.raises(ValueError):
        _confined_axial(2, mode="endpoint").load_checkpoint(path)


@pytest.mark.parametrize("portable", [False, True])
@pytest.mark.parametrize("source", ["plane_strain", "axisymmetric"])
def test_creep_checkpoint_rejects_other_kinematics_on_same_grid(tmp_path, portable, source):
    target = "axisymmetric" if source == "plane_strain" else "plane_strain"
    paused = _confined_axial(2, assumption=source)
    paused.solve(until=.5)
    checkpoint = paused.save_checkpoint(tmp_path / "state.npz", portable=portable)
    other = _confined_axial(2, assumption=target)
    with pytest.raises(ValueError):
        other.load_checkpoint(checkpoint)
    assert other.accepted_time == 0.
    np.testing.assert_array_equal(other.solution.x.array, 0.)
    fresh = _confined_axial(2, assumption=source)
    fresh.load_checkpoint(checkpoint)
    assert fresh.accepted_time == .5
