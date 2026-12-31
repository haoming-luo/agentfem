# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent checks of unit-thickness, small-strain planar plasticity."""
import numpy as np
import pytest

from agentfem import constitutive, fields, mesh, models, solvers, steps, studies
from agentfem.constitutive.plasticity import J2PlasticState, _plane_stress_update


@pytest.mark.parametrize("law", [
    constitutive.J2LinearIsotropicHardening(210000., .3, 350., 1300.),
    constitutive.J2TabulatedIsotropicHardening(210000., .3,
        constitutive.TabulatedIsotropicHardening((0., .01), (350., 380.))),
    # Keep local return-map rounding well below the finite-difference signal.
    constitutive.ChabocheCombinedHardening(210000., .3, 350., (1000.,), (20.,),
                                           local_tolerance=1.e-13),
])
def test_plane_stress_tangent_and_cyclic_history(law):
    old = law.initial_state() if hasattr(law, "initial_state") else J2PlasticState()
    direction = np.array([[.7, .2, 0.], [.2, -.3, 0.], [0., 0., 0.]])
    for level in (.0002, .006, .0059, -.005):
        strain = np.diag([level, -.2*level, 0.])
        strain[0,1] = strain[1,0] = .3*level
        update = _plane_stress_update(law, strain, old)
        assert abs(update.stress[2,2]) < 1.e-8
        assert abs(np.trace(update.state.plastic_strain)) < 1.e-12
        predicted = np.einsum("ijkl,kl->ij", update.algorithmic_tangent, direction)
        h = 1.e-7
        p,m = [_plane_stress_update(law, strain+x*h*direction, old).stress for x in (1.,-1.)]
        np.testing.assert_allclose((p-m)/(2*h), predicted, rtol=1.e-5, atol=1.e-3)
        old = update.state


def planar(assumption, iterations=30):
    domain = mesh.rectangle((0.,0.), (1.,1.), (2,1), cell_type="quadrilateral")
    model = models.create(study=studies.static_solid(
        dimension=2, nonlinear=True, assumption=assumption), mesh=domain)
    u = model.field(fields.displacement(domain))
    law = model.material(constitutive.J2LinearIsotropicHardening(210000., .3, 350., 1300.))
    model.fix(u, on=mesh.face(domain, axis="x", value=0., tag=1), component=0)
    model.fix(u, on=mesh.face(domain, axis="x", value=1., tag=2), component=0, value=.006)
    if assumption == "plane_stress":
        model.fix(u, on=mesh.face(domain, axis="y", value=0., tag=3), component=1)
    else:
        model.fix(u, location=lambda x: np.ones(x.shape[1], dtype=bool), component=1)
    return model.step(target=u, material=law, incrementation=steps.fixed(4), progress=False,
                      solver_options=solvers.newton(maximum_iterations=iterations,
                        relative_tolerance=1.e-9, absolute_tolerance=1.e-9))


@pytest.mark.parametrize("assumption", ["plane_strain", "plane_stress"])
def test_planar_step_and_restart(assumption, tmp_path):
    step = planar(assumption)
    step.solve(until=.5)
    checkpoint = step.save_checkpoint(tmp_path/"planar.npz", portable=False)
    step.solve()
    stress = step.state.stress.values
    if assumption == "plane_strain":
        expected = step.material.update(np.diag([.006, 0., 0.])).stress
    else:
        p = (210000.*.006 - 350.)/(210000.+1300.)
        expected = np.diag([350.+1300.*p, 0., 0.])
    np.testing.assert_allclose(stress, np.broadcast_to(expected, stress.shape), atol=1.e-7)
    resumed = planar(assumption)
    resumed.load_checkpoint(checkpoint)
    resumed.solve()
    np.testing.assert_allclose(resumed.state.stress.values, stress, atol=1.e-8)
    other = planar("plane_stress" if assumption=="plane_strain" else "plane_strain")
    with pytest.raises(ValueError, match="differs"):
        other.load_checkpoint(checkpoint)


def test_failed_plane_stress_increment_preserves_committed_history():
    step = planar("plane_stress", iterations=1)
    before = step.state.snapshot()
    with pytest.raises(RuntimeError, match="did not converge.*last accepted=0, target=0.25,.*residual="):
        step.solve()
    assert not np.any(step.solution.x.array)
    for name, field in step.state.snapshot().items():
        np.testing.assert_array_equal(field, before[name])
