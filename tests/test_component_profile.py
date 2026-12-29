# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""End bending with a free transverse trace; also run with two MPI ranks."""

import numpy as np
import pytest

from agentfem import amplitudes, constitutive, fields, mesh, models, results, steps, studies


def _strip(creep=False):
    domain = mesh.rectangle((0.0, 0.0), (4.0, 1.0), (8, 1))
    study = (
        studies.creep_solid(dimension=2, assumption="plane_strain")
        if creep
        else studies.static_solid(dimension=2, assumption="plane_stress", nonlinear=True)
    )
    model = models.create(study=study, mesh=domain)
    u = model.field(fields.displacement(domain, degree=2))
    end = mesh.face(domain, axis="x", value=4.0, tag=2)
    return model, u, end


@pytest.mark.parametrize("creep", [False, True])
def test_profile_reversal_work_and_free_transverse_trace(creep, monkeypatch):
    model, u, end = _strip(creep)
    E, theta, nu = 2.0e5, 0.001, 0.0 if creep else 0.25
    law = (
        constitutive.isotropic_power_law(
            young=E, poisson=nu, density=1.0, coefficient=0.0, stress_exponent=2.0
        )
        if creep
        else constitutive.J2LinearIsotropicHardening(
            young=E, poisson=nu, yield_stress=1.0e4, hardening_modulus=0.0
        )
    )
    model.material(law)
    model.fix(u, on=mesh.face(model.mesh, axis="x", value=0.0, tag=1), component=0)
    model.pin(u, at=(0.0, 0.0), components="y")
    support = model.prescribe(
        u, on=end, component="x", profile=lambda x: theta * np.round(x[1], 14)
    )
    (bc,) = support.bcs
    comm = model.mesh.comm
    counts = comm.allgather(bc.dof_indices()[1])
    assert sum(counts) == 3
    if comm.size == 1:
        assert np.count_nonzero(support.dirichlet[0].value.value) == 2
    if comm.size == 2:
        assert min(counts) == 0
    options = dict(
        target=u,
        incrementation=steps.fixed(2),
        progress=False,
        amplitude=amplitudes.tabular([0.0, 0.5, 1.0], [0.0, 1.0, -0.5]),
        quadrature_degree=4,
        **({"duration": 1.0} if creep else {}),
    )
    if creep and comm.size > 1:
        with pytest.raises(NotImplementedError, match="Run this Step in serial"):
            model.step(**options)
        return
    step = model.step(**options)
    step.solve(until=0.5)
    if not creep:
        accepted = u.value.x.array.copy()
        before = support.dirichlet[0].value.value.copy()
        with monkeypatch.context() as patch:

            def reject(*args, **kwargs):
                raise RuntimeError("reject after equilibrium")

            patch.setattr(step, "_record_energy", reject)
            with pytest.raises(RuntimeError, match="reject after equilibrium"):
                step.solve()
        np.testing.assert_array_equal(u.value.x.array, accepted)
        np.testing.assert_array_equal(support.dirichlet[0].value.value, before)
        assert len(step.energy_history) == 1
    step.solve()
    # Exact pure bending: ux=k*x*y, uy=-k*(x²+nu*y²)/2; sigma_xx=E*k*y.
    # The first station's generalized reaction is integral(sigma_xx * theta*y, y).
    for frame, scale in zip(step.energy_history, (1.0, -0.5), strict=True):
        q = E * theta**2 / (3 * 4.0)
        assert frame.generalized_reaction == pytest.approx(scale * q, rel=1.0e-9)
        assert frame.external_work == pytest.approx(0.5 * scale**2 * q, rel=1.0e-9)
    k = -0.5 * theta / 4.0
    np.testing.assert_allclose(
        results.probe(u, at=(4.0, 1.0)),
        [4.0 * k, -k * (16.0 + nu) / 2],
        rtol=1.0e-9,
        atol=1.0e-13,
    )


def test_invalid_profiles_do_not_register_constraints():
    model, u, end = _strip()
    for spec in (
        dict(value=0.0, profile=lambda x: x[1]),
        dict(profile=1.0),
        dict(profile=lambda x: x),
        dict(profile=lambda x: x[1] + np.nan),
        dict(profile=lambda x: x[1] + 1j),
        dict(profile=lambda x: x[1], components=(0, 1)),
    ):
        with pytest.raises(ValueError, match="profile"):
            model.prescribe(u, on=end, component="x", **spec)
    with pytest.raises(ValueError, match="no nodes"):
        model.prescribe(u, location=lambda x: x[0] > 5.0, component="x", profile=lambda x: x[1])
    with pytest.raises(ValueError, match="profile"):
        model.prescribe(u, on=end, component=0.5, profile=lambda x: x[1])
    assert not model.constraints
    history = model.prescribe(u, lambda t: t**2, on=end, component=0)
    assert history.update(0.5) == 0.25
