# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Thickness integration and small bending increments against independent controls."""
import numpy as np
import pytest
from mpi4py import MPI

from agentfem import amplitudes, constitutive, elements, mesh, models, operators, solvers, steps, studies
from agentfem.backends._free_newton import solve_free_newton


@pytest.mark.parametrize("h", [.004, 2.5])
@pytest.mark.parametrize("rule,n", [
    ("simpson", 7), ("simpson", 13), ("gauss_legendre", 6),
    ("split_lobatto", 5), ("split_lobatto", 7), ("split_lobatto", 13)])
def test_thickness_moments_and_kink(rule, n, h):
    z, w = elements.thickness_quadrature(h, layers=n, rule=rule)
    assert len(w) == len(z) == n and np.all(w > 0) and np.all(np.diff(z) > 0)
    np.testing.assert_allclose(z/h, -z[::-1]/h, atol=1e-14)
    assert w.sum() == pytest.approx(h)
    assert w @ (z*z) == pytest.approx(h**3/12, abs=h**3*1.e-12)
    if rule != "gauss_legendre":
        assert z[0] == -h/2 and z[-1] == h/2
        exact = 26/27 if rule == "simpson" and n == 7 else 1.
        assert (w @ abs(z))*4/h**2 == pytest.approx(exact)
    if rule == "split_lobatto":
        # Lobatto on each half: m=(n+1)/2 -> exact through degree n-2.
        assert np.count_nonzero(z == 0) == 1
        for power in range(1, n-1):
            assert w @ abs(2*z/h)**power == pytest.approx(h/(power+1))


@pytest.mark.parametrize("rule,n", [("split_lobatto", 3), ("split_lobatto", 8),
                                     ("simpson", 4), ("gauss_legendre", True), ("other", 7)])
def test_reject_invalid_rules(rule,n):
    with pytest.raises(ValueError):
        elements.thickness_quadrature(2., layers=n, rule=rule)


def test_compensated_free_correction_below_ulp():
    offset = 2.**52
    options = solvers.newton(absolute_tolerance=1.e-12, relative_tolerance=1.e-14)
    def residual(x, low):
        return (x-offset)+low-.25, np.eye(1), low.copy()
    start = np.array([offset])
    x, status = solve_free_newton(options, initial=start, free=[0], assemble=residual, compensated=True)
    assert status.converged and status.residual_norm == 0.
    assert x[0] == offset and status.payload[0] == .25
    _, failed = solve_free_newton(options, initial=start, free=[0], assemble=lambda x: residual(x,np.zeros(1)))
    assert not failed.converged


@pytest.mark.parametrize("rule,n", [("split_lobatto",7),("gauss_legendre",6),("simpson",9)])
def test_section_kinematics_and_reactions(rule,n):
    domain = mesh.rectangular_surface((0.,0.,0.), (2.,1.,0.), (4,2), comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=3,assumption="shell",nonlinear=True),
                          mesh=domain)
    E, k, h = 1800., .003, .3
    model.material(constitutive.J2LinearIsotropicHardening(young=E,poisson=0.,yield_stress=16.))
    shell = operators.plastic_shell(model, interpolation="DKT", layers=n, thickness=h,
                                    thickness_rule=rule, local_gradients=True)
    left = mesh.face(domain,axis="x",value=0.,tag=1)
    right = mesh.face(domain,axis="x",value=2.,tag=2)
    model.fix(shell.displacement,on=left,components=("x","y","z"),name="root")
    model.fix(shell.rotation,on=left,components=("x","y"),name="fixed")
    model.fix(shell.displacement,on=right,component="z",value=2*k,name="z")
    tip = model.fix(shell.rotation,on=right,component="y",value=-2*k,name="tip")
    step = model.step(target=shell,amplitude=amplitudes.ramp(),duration=1.,incrementation=steps.fixed(2))
    result = step.solve_result()
    state = shell.section_response()
    assert result.metadata["step"]["thickness_rule"] == rule
    assert step.reaction(tip) == pytest.approx(-E*h**3*k/12)
    np.testing.assert_allclose(state["N"],0.,atol=1e-11)
    np.testing.assert_allclose(state["M"][:,:,0], -E*h**3*k/12, atol=1e-11)
    np.testing.assert_allclose(state["stress"][:,:,:,0]+E*k*state["z"],0.,atol=1e-10)
    assert not shell.equivalent_plastic_strain.any()
    state["z"][:] = 0.
    assert shell.z[0] < 0.
