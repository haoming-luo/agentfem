# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent small-rotation plate and membrane acceptance tests."""
import numpy as np
import pytest
from mpi4py import MPI

from agentfem import amplitudes, constitutive, mesh, models, operators, solvers, steps, studies


def sheet(*, thickness=.2, layers=5, strength=12., young=1200., diagonal="00-11",
          cells=(3,2), hardening=0., support=("x","y","z"), local_gradients=False):
    domain = mesh.rectangular_surface((0.,0.,0.), (2.,1.,0.), cells,
                                     diagonal=diagonal, comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(
        dimension=3,assumption="shell",nonlinear=True),mesh=domain)
    model.material(constitutive.J2LinearIsotropicHardening(
        young=young,poisson=0.,yield_stress=strength,hardening_modulus=hardening))
    shell = operators.plastic_shell(model, thickness=thickness, layers=layers, interpolation="DKT",
                                    local_gradients=local_gradients)
    left = mesh.face(domain,axis="x",value=0.,tag=1)
    right = mesh.face(domain,axis="x",value=2.,tag=2)
    model.fix(shell.displacement,on=left,components=support,name="left")
    model.fix(shell.rotation,on=left,components=("x","y"),name="root")
    return model,shell,right


def step(m,s,*,n=4,options=None,amplitude=None):
    return m.step(target=s,amplitude=amplitude or amplitudes.ramp(),duration=2.,
                  incrementation=steps.fixed(n),solver_options=options or solvers.newton())


@pytest.mark.parametrize("h,n,diagonal",[(.15,3,"alternate_i"),(.3,7,"alternate_j")])
def test_constant_curvature_patch(h,n,diagonal,tmp_path):
    m,s,edge = sheet(thickness=h,layers=n,diagonal=diagonal)
    k = .01
    m.fix(s.displacement,on=edge,component="z",value=.5*k*2**2,name="tip")
    moment = m.fix(s.rotation,on=edge,component="y",value=-k*2,name="moment")
    ramp = step(m,s)
    out = ramp.solve_result(output=tmp_path/"path.xdmf")
    assert set(out.fields) >= {"U","UR_CELL","PE_NORM_MAX","PEEQ_MAX"}
    assert ramp.reaction(moment) == pytest.approx(-1200.*h**3*k/12)
    assert not s.plastic_strain.any()
    assert s.accepted_increment==4 and s.accepted_time==2.


def test_edge_traction_and_membrane_response():
    m,s,edge = sheet()
    m.traction((.6,0.,0.), on=edge)
    step(m,s).solve()
    u = s.displacement.collapse()
    x = u.function_space.tabulate_dof_coordinates()[:,0]
    np.testing.assert_allclose(u.x.array.reshape(-1,3)[:,0],.6*x/(1200.*.2),atol=1.e-11)


@pytest.mark.parametrize("hardening", [0., 240.])
def test_membrane_yield_then_unload(hardening):
    # Free lateral contraction produces a uniform uniaxial stress.
    m,s,edge = sheet(cells=(1,2), support=("x","z"), hardening=hardening)
    m.fix(s.displacement,location=lambda x:np.isclose(x[1],0.),component="y",name="symmetric")
    drive = m.fix(s.displacement,on=edge,component="x",value=.06,name="stretch")
    ramp = step(m,s,n=2,amplitude=amplitudes.as_amplitude(lambda t: 2*t if t<=.5 else 1.-(t-.5)/3))
    reactions, accumulated = [], []
    def capture(state, t):
        reactions.append(ramp.reaction(drive))
        accumulated.append(state.equivalent_plastic_strain)
    ramp.solve(accepted=capture)
    p = (1200.*.03 - 12.) / (1200. + hardening)
    peak = 12. + hardening*p
    np.testing.assert_allclose(reactions,[.2*peak,.2*(peak-6.)],atol=1.e-8)
    np.testing.assert_allclose(accumulated, p, atol=1.e-10)
    np.testing.assert_allclose(s.plastic_strain[...,0], p, atol=1.e-10)


def test_combined_membrane_bending_tangent():
    _, s, _ = sheet(hardening=175.)
    rng = np.random.default_rng(42)
    x, d = rng.standard_normal((2, s.state.x.array.size))
    x *= .02
    _, K, (_, trial) = s.assemble(x)
    h = 1.e-7
    fd = (s.assemble(x+h*d)[0] - s.assemble(x-h*d)[0])/(2*h)
    assert np.linalg.norm(K@d-fd) < 1.e-6*np.linalg.norm(fd)
    assert trial.any() and not s.equivalent_plastic_strain.any()


@pytest.mark.parametrize("local_gradients", [False, True])
def test_failed_trial_does_not_modify_accepted_state(local_gradients):
    m,s,edge = sheet(strength=1., local_gradients=local_gradients)
    m.fix(s.displacement,on=edge,component="z",value=.06,name="tip")
    ramp = step(m,s,n=6,options=solvers.newton(maximum_iterations=1,
                absolute_tolerance=1.e-13,relative_tolerance=1.e-13))
    accepted = []
    def keep(state,f):
        accepted.append((state.accepted_time,state.state.x.array.copy(),state.plastic_strain,
                         state.equivalent_plastic_strain, state.section_response()["strain"]))
    with pytest.raises(RuntimeError,match="rejected"):
        ramp.solve(accepted=keep)
    assert 0 < len(accepted) < 6 and s.accepted_time==accepted[-1][0]
    np.testing.assert_array_equal(s.state.x.array,accepted[-1][1])
    np.testing.assert_array_equal(s.plastic_strain,accepted[-1][2])
    np.testing.assert_array_equal(s.equivalent_plastic_strain,accepted[-1][3])
    np.testing.assert_array_equal(s.section_response()["strain"],accepted[-1][4])


def test_invalid_section_and_drilling():
    with pytest.raises(ValueError,match="Simpson"):
        sheet(layers=4)
    m,s,edge = sheet()
    m.fix(s.rotation,on=edge,component="z",value=.1)
    with pytest.raises(ValueError,match="drilling"):
        step(m,s)
