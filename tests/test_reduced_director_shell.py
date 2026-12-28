# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent patch, null-space and mode checks for the one-point Q4."""
import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.spatial.transform import Rotation

from agentfem import constitutive
from agentfem.mechanics.director_shell import DirectorShell


@pytest.fixture(autouse=True)
def _require_native_q4():
    native = pytest.importorskip("agentfem._hill_surface")
    if not hasattr(native, "_q4_create"):
        pytest.skip("requires native director-shell extension")


E = RHO = 1000.
THICKNESS, DT = .05, .001
YIELD, HARDENING = 20., 100.
RECT = np.array([[-1., -.5, 0.], [1., -.5, 0.], [1., .5, 0.], [-1., .5, 0.]])
SKEW = np.array([[-1., -.4, 0.], [.9, -.8, 0.], [1.1, .6, 0.], [-.6, .5, 0.]])


def _shell(x=RECT, cells=((0, 1, 2, 3),), *, nu=.25, **options):
    material = constitutive.Hill48Plasticity(
        young=E, poisson=nu, ratios=(1.,)*6, plastic_strain=(0., 1.),
        yield_stress=(YIELD, YIELD + HARDENING))
    options.setdefault("hourglass", .05)
    return DirectorShell(coordinates=x, cells=np.asarray(cells, dtype=np.int32),
                         thickness=THICKNESS, density=RHO, material=material,
                         dt=DT, **options)


def _rotated(x, u, rotation):
    # The unknown is the difference from the initial director, not an angle.
    normal = np.array([0., 0., 1.])
    spatial = (x + u[:, :3]) @ rotation.T - x + [.5, -.8, 2.]
    directors = (normal + u[:, 3:]) @ rotation.T - normal
    return np.column_stack((spatial, directors))


def test_distorted_patch_is_objective_and_transmits_uniform_edge_tractions():
    shell = _shell(SKEW)
    Q = Rotation.from_rotvec([1.1, -.43, .74]).as_matrix()
    u = np.zeros((4, 6))
    rigid = shell.probe(_rotated(SKEW, u, Q))
    np.testing.assert_allclose(rigid["internal"], 0., atol=2.e-12)
    np.testing.assert_allclose(rigid["layers"], 0., atol=3.e-11)

    # Infinitesimal virtual work against independent tractions on each edge.
    strain = np.array([[.4, -.2], [-.2, -.1]])
    u[:, :2] = SKEW[:, :2] @ strain
    nu = .25
    sigma = E/(1.-nu**2)*((1.-nu)*strain + nu*np.trace(strain)*np.eye(2))
    edge = np.roll(SKEW, -1, axis=0) - SKEW
    outward = np.column_stack((edge[:, 1], -edge[:, 0]))
    tractions = THICKNESS*outward @ sigma
    expected = .5*(tractions + np.roll(tractions, 1, axis=0))
    eps = 1.e-5
    plus = shell.probe(eps*u)
    minus = shell.probe(-eps*u)
    derivative = (plus["internal"] - minus["internal"])/(2*eps)
    np.testing.assert_allclose(derivative[:, :2], expected, rtol=1.e-8, atol=1.e-8)
    np.testing.assert_allclose(derivative[:, 2:], 0., atol=1.e-8)
    rotated = shell.probe(_rotated(SKEW, eps*u, Q))
    np.testing.assert_allclose(rotated["internal"].reshape(-1, 3),
                               plus["internal"].reshape(-1, 3) @ Q.T, atol=1.e-12)


@pytest.mark.parametrize("layers", [3, 7])
def test_constant_curvature_gives_layer_stresses_and_exact_bending_moment(layers):
    shell = _shell(layers=layers)
    # The chord lies in the xy plane. The directors have slope kappa at
    # the centre, unit length at both ends, and zero mean transverse shear.
    kappa = .2
    x = RECT[:, 0]
    u = np.zeros((4, 6))
    u[:, 3] = kappa*x
    u[:, 5] = np.sqrt(1.-u[:, 3]**2) - 1.
    result = shell.probe(u)
    mean, dev, shear, peeq = result["layers"][0].T
    z = np.linspace(-THICKNESS/2, THICKNESS/2, layers)
    modulus = E/(1.-.25**2)
    np.testing.assert_allclose(mean + dev, modulus*kappa*z, atol=1.e-11)
    np.testing.assert_allclose(mean - dev, .25*modulus*kappa*z, atol=1.e-11)
    np.testing.assert_allclose([shear, peeq], 0., atol=1.e-12)
    # Project the assembled forces onto du/dkappa. This tests the weights,
    # thickness powers and end couples, independent of the reported stresses.
    du = np.zeros_like(u)
    du[:, 3] = x
    du[:, 5] = -kappa*x*x/(1. + u[:, 5])
    area = 2.
    moment = np.sum(result["internal"]*du)/area
    assert moment == pytest.approx(modulus*THICKNESS**3*kappa/12, rel=1.e-10)
    # Now hold the directors fixed and dilate x to lambda*x. The current
    # curvature becomes kappa/lambda, so even with zero membrane stress
    # the incremental bending work M*d(kappa) is nonzero at lambda=1.
    dilation = result["internal"][:, 0] @ x / area
    assert dilation == pytest.approx(-moment*kappa, rel=1.e-10)


def test_shear_yielding_and_probes_leave_accepted_state_untouched():
    shell = _shell()
    gamma = .12
    u = np.zeros((4, 6))
    u[:, 0] = gamma*RECT[:, 1]
    mean, dev, shear, peeq = shell.probe(u)["layers"][0].T
    # q = sqrt(3)*tau, gamma_plastic = sqrt(3)*p for a pure shear return.
    G = E/(2*(1.+.25))
    p = (np.sqrt(3)*G*gamma - YIELD)/(3*G + HARDENING)
    assert p > 0.
    np.testing.assert_allclose(peeq, p, rtol=1.e-10)
    np.testing.assert_allclose(shear, (YIELD+HARDENING*p)/np.sqrt(3), rtol=1.e-10)
    np.testing.assert_allclose([mean, dev], 0., atol=1.e-11)
    np.testing.assert_array_equal(shell.state.layers, 0.)
    np.testing.assert_array_equal(shell.probe(np.zeros_like(u))["layers"], 0.)


def test_warp_stabilization_and_only_six_rigid_modes():
    warp = np.zeros((4, 6))
    warp[:, 2] = [.03, -.03, .03, -.03]
    energies = []
    for factor in (.025, .05):
        result = _shell(hourglass=factor).probe(warp)
        np.testing.assert_allclose(result["layers"], 0., atol=1.e-12)
        energy = result["hourglass_energy"]
        assert energy > 0.
        assert np.sum(result["internal"]*warp) == pytest.approx(2*energy, rel=1.e-10)
        energies.append(energy)
    assert energies[1] == pytest.approx(2*energies[0], rel=1.e-10)

    # Four nodes x (3 translations + 2 independent director components).
    shell = _shell(SKEW)
    basis = np.zeros((20, 4, 6))
    basis[:, :, :5] = np.eye(20).reshape(20, 4, 5)
    stiffness = _linearization(shell, basis)
    spectrum = np.linalg.eigvalsh(stiffness)
    floor = 1.e-8*spectrum[-1]
    assert abs(spectrum[:6]).max() < floor < spectrum[6], spectrum


def _linearization(shell, basis):
    # Differentiate actual residuals, not a separately coded stiffness.
    eps = 1.e-6
    columns = [(shell.probe(eps*u)["internal"] - shell.probe(-eps*u)["internal"])/(2*eps)
               for u in basis]
    matrix = basis.reshape(len(basis), -1) @ np.asarray(columns).reshape(len(basis), -1).T
    np.testing.assert_allclose(matrix, matrix.T, rtol=1.e-8, atol=2.e-8)
    return .5*(matrix + matrix.T)


def test_free_bending_mode_converges_and_advances_a_quarter_cycle():
    # Unit cantilever, width .1, zero Poisson contraction. Compare with
    # Euler-Bernoulli at the same slenderness as the existing Q1 shell gate.
    reference = 1.875104068711961**2*THICKNESS*np.sqrt(E/(12*RHO))
    errors = []
    for n in (4, 8, 16):
        nodes = np.array([(x, y, 0.) for x in np.linspace(0., 1., n+1) for y in (0., .1)])
        cells = [(i, i+2, i+3, i+1) for i in range(0, 2*n, 2)]
        fixed = np.zeros((len(nodes), 6), dtype=bool)
        fixed[:2] = True
        shell = _shell(nodes, cells, nu=0., fixed=fixed)
        # Group both edges into one transverse shift and director tilt per station.
        basis = np.zeros((2*n, len(nodes), 6))
        for i in range(n):
            basis[2*i, 2*i+2:2*i+4, 2] = 1.
            basis[2*i+1, 2*i+2:2*i+4, 3] = 1.
        stiffness = _linearization(shell, basis)
        total = RHO*.1*THICKNESS
        inertia = total*THICKNESS**2/12
        expected = np.tile([total, inertia], (len(nodes), 1))/(2*n)
        expected[[0, 1, -2, -1]] *= .5
        np.testing.assert_allclose(shell.mass, expected, rtol=1.e-12)
        masses = expected[2:].reshape(n, 2, 2).sum(axis=1)
        values, modes = eigh(stiffness, np.diag(masses.ravel()))
        omega = np.sqrt(values[0])
        errors.append(abs(omega/reference-1.))
    assert errors[0] > errors[1] > errors[2] and errors[-1] < .02, errors

    shape = np.tensordot(modes[:, 0], basis, axes=1)
    amplitude = 1.e-6
    shape *= amplitude/np.max(np.abs(shape[:, 2]))
    motion = _shell(nodes, cells, nu=0., fixed=fixed, initial_velocity=omega*shape)
    steps = round(np.pi/(2*omega*DT))
    motion.advance(steps)
    np.testing.assert_allclose(motion.state.u[:, 2], shape[:, 2]*np.sin(omega*DT*steps),
                               atol=amplitude*1.e-4, rtol=0.)
    np.testing.assert_allclose(motion.state.v[:, 2], omega*shape[:, 2]*np.cos(omega*DT*steps),
                               atol=omega*amplitude*1.e-4, rtol=0.)

def _press(*, dt=DT, damping=0., overtravel=False):
    from agentfem import amplitudes as amp, boundary_models as bm, interactions
    zero = amp.constant(0.)
    law = interactions.ContactProperty(normal=bm.frictionless_penalty_contact_law(1000.),
        friction=bm.penalty_coulomb_friction_law(.2, 500.))
    faces = []
    for sign, side in ((1, "top"), (-1, "bottom")):
        xyz = RECT*5
        xyz[:, 2] = sign*THICKNESS/2
        tri = np.array([[0, 1, 2], [0, 2, 3]])
        surface = bm.triangulated_rigid_surface(vertices=xyz,
            triangles=tri[:, ::-1] if sign>0 else tri, name=side)
        # Clamp, stick, slide, reverse, release and touch again.
        z = np.array([0., -.005, -.005, -.005, -.005, .001, -.005, -.005])
        if overtravel:
            z[-1] = -.04
        t = np.arange(8)*DT
        x = np.array([0., 0., .001, .006, .005, .005, .005, .005])
        motion = (amp.tabular(t,x) if sign > 0 else zero, zero, amp.tabular(t, sign*z))
        faces.append(law.shell_surface(surface, side=side, name=side,
                                        rim="leave", translation=motion))
    return _shell(fixed=np.ones((4,6), bool), tools=faces, contact_damping=damping)


def test_nodal_pair_friction_moment_release_and_resume(tmp_path):
    step = _press()
    step.advance(1)
    for name, f in (("top", -10.), ("bottom", 10.)):
        r = step.state.contacts[name]
        np.testing.assert_allclose(r["force"], [0.,0.,f], atol=1.e-12)
        assert r["active"] == 4
    step.advance(1)
    r = step.state.contacts["top"]
    np.testing.assert_allclose(r["force"], [1.,0.,-10.], atol=1.e-12)
    np.testing.assert_allclose(r["moment"], [0.,.025,0.], atol=1.e-12)
    step.advance(1)
    r = step.state.contacts["top"]
    assert r["force"][0] == pytest.approx(2.)
    assert r["friction_dissipation"] == pytest.approx(.008)
    path = tmp_path/"q4.npz"
    step.save(path, path_identity="paired")
    other = _press()
    other.load(path, path_identity="paired")
    for plan in (step, other):
        plan.advance(1)
        assert plan.state.contacts["top"]["force"][0] == pytest.approx(1.)
        plan.advance(1)
        assert plan.state.contacts["top"]["active"] == 0
        plan.advance(1)
        np.testing.assert_allclose(plan.state.contacts["top"]["force"], [0.,0.,-10.], atol=1.e-12)
    assert step.state.energy == other.state.energy
    with pytest.raises(ValueError, match="match"):
        _press(damping=.08).load(path, path_identity="paired")


def test_failed_trial_still_publishes_last_accepted_generation():
    failed, normal = _press(overtravel=True), _press()
    normal.advance(6)
    with pytest.raises(RuntimeError, match="contact envelope|penetration"):
        failed.advance(7)
    assert failed.increment == 6
    assert failed.state.energy == normal.state.energy
    np.testing.assert_array_equal(failed.state.layers, normal.state.layers)
    for name in ("top","bottom"):
        np.testing.assert_array_equal(failed.state.contacts[name]["force"], normal.state.contacts[name]["force"])
    with pytest.raises(RuntimeError):
        failed.advance(1)
    assert failed.increment == 6


def test_kirchhoff_twist_not_penalized_as_hourglass():
    # Bilinear transverse displacement is an exact Kirchhoff twist on a
    # rectangle. Its full restoring work comes from through-thickness shear.
    x, y = RECT[:, :2].T
    k = .02
    u = np.zeros((4, 6))
    u[:, 2], u[:, 3], u[:, 4] = k*x*y, -k*y, -k*x
    u[:, 5] = np.sqrt(1.-k*k*(x*x+y*y))-1.
    reference = E/2.5 * 2*THICKNESS**3*k*k/3
    for hg in (.015, .045, .09):
        r = _shell(hourglass=hg).probe(u)
        assert r["hourglass_energy"] < 1.e-24
        assert np.sum(r["internal"]*u) == pytest.approx(reference, rel=1.e-10)


def test_discrete_work_counts_inertia_and_director_projection(tmp_path):
    v = np.zeros((4, 6))
    v[0, 3:5] = [1., 2.]
    v[1, 2] = -.2
    s = _shell(initial_velocity=v)
    e0 = s.state.energy["kinetic"]
    with pytest.raises(AttributeError):
        s.dt = 42.
    s.advance(81)
    s.save(tmp_path/"saved.npz", path_identity="kick")
    t = _shell(initial_velocity=v)
    t.load(tmp_path/"saved.npz", path_identity="kick")
    for plan in (s, t):
        plan.advance(419)
        e = plan.state.energy
        assert e["projection_loss"] > 0 and e["kinetic_correction"] > 0
        assert e["kinetic"] - e["kinetic_correction"] + e["projection_loss"] == pytest.approx(
            e0 + e["external_work"] - e["internal_work"], abs=1.e-12)
    assert t.state.energy == s.state.energy


def test_worker_failure_drains_peers_and_leaves_a_reusable_committed_state(tmp_path):
    # Two disconnected patches. Invert only the cell owned by a worker
    # in the first trial, leaving the caller's cell and accepted state valid.
    x = np.vstack((RECT, RECT + [4., 0., 0.]))
    v = np.zeros((8, 6))
    v[4:, 0] = -2*RECT[:, 0]/DT
    shell = _shell(x, np.arange(8).reshape(2, 4), initial_velocity=v)
    old = shell.state
    for count in (2, 1, 2):
        with pytest.raises(RuntimeError, match="reversed Q4 director at cell 1"):
            shell.advance(1, workers=count)
        assert shell.increment == 0
        assert shell.state.energy == old.energy
        np.testing.assert_array_equal(shell.state.v, old.v)
        np.testing.assert_array_equal(shell.state.layers, old.layers)
        np.testing.assert_allclose(shell.probe(np.zeros_like(v))["internal"], 0., atol=1.e-12)


def test_unscaled_dt_and_contact_controls_refuse_unsafe_or_ambiguous_inputs():
    shell = _shell()
    with pytest.raises(ValueError, match="mass target"):
        _shell(mass_target_dt=-DT)
    with pytest.raises(ValueError, match="controls"):
        _shell(contact_thickness_limit="facet")
    with pytest.raises(ValueError, match="Simpson"):
        _shell(layers=4)
    with pytest.raises(ValueError, match="counterclockwise"):
        _shell(RECT[::-1])
    assert shell.summary()["mass_factor"] == pytest.approx(1.)
    assert shell.summary()["rotary_factor"] == pytest.approx(1.)
    with pytest.raises(ValueError, match="initial estimate"):
        DirectorShell(coordinates=RECT, cells=[[0, 1, 2, 3]], thickness=THICKNESS,
                      density=RHO, hourglass=.05, dt=2*shell.summary()["physical_dt_estimate"],
                      material=constitutive.Hill48Plasticity(
                          young=E, poisson=.25, ratios=(1.,)*6, plastic_strain=(0., 1.),
                          yield_stress=(YIELD, YIELD+HARDENING)))


def test_positive_centre_area_does_not_hide_a_folded_corner():
    u = np.zeros((4, 6))
    u[2, :2] = [-1.5, -.75]
    sheet = _shell(initial_velocity=u/DT)
    with pytest.raises(RuntimeError, match="Folded"):
        sheet.probe(u)
    with pytest.raises(RuntimeError, match="Folded"):
        sheet.advance(1)
    assert sheet.increment == 0


@pytest.mark.parametrize("x, shear, stabilization", [
    (RECT*[20., 1., 1.], .83, "uniform"),
    (RECT, 20., "uniform"),
    (RECT*[.5, 1., 1.], .65, "uniform"),
    (SKEW, .83, "uniform"),
    (SKEW, .83, "enhanced"),
])
def test_initial_dt_covers_the_discrete_shear_and_twist_modes(x, shear, stabilization):
    sheet = _shell(x, shear_factor=shear, membrane_stabilization=stabilization)
    basis = np.zeros((20, 4, 6))
    basis[:, :, :5] = np.eye(20).reshape(20, 4, 5)
    k = _linearization(sheet, basis)
    scale = np.sqrt(sheet.mass[:, [0, 0, 0, 1, 1]]).ravel()
    w2 = np.linalg.eigvalsh(k/np.outer(scale, scale))[-1]
    assert w2*sheet.summary()["initial_dt_estimate"]**2 <= 4.


def test_uniform_biaxial_expansion_has_the_predicted_plastic_turning_point():
    # A free square, half-side 1. Its lumped corner mass gives kinetic
    # energy per initial volume rho*v_x² (v_y has the same magnitude).
    # For equal biaxial stress s, each in-plane log strain is s/C + p/2,
    # with C=E/(1-nu). Energy at rest is s²/C + integral(Y(p) dp).
    # This checks the trajectory, not just stresses along a computed path.
    C = E/(1.-.25)
    p = .04
    peak = YIELD + HARDENING*p
    work = YIELD*p + HARDENING*p*p/2
    speed = np.sqrt((peak**2/C + work)/RHO)
    x = RECT*[1., 2., 1.]
    v = np.zeros((4, 6))
    v[:, :2] = x[:, :2]*speed
    shell = _shell(x, initial_velocity=v)
    for _ in range(4000):
        shell.advance(1)
        state = shell.state
        if state.v[2, 0] <= 0.:
            break
    else:
        pytest.fail("The expanding sheet did not turn around.")
    stretch = np.exp(peak/C + p/2)
    np.testing.assert_allclose(state.u[:, :2], x[:, :2]*(stretch-1.), atol=4.e-8)
    np.testing.assert_allclose(state.layers[0, :, 3], p, atol=7.e-8)
    assert state.energy["plastic_work"] == pytest.approx(work*4*THICKNESS, rel=3.e-6)
    # At the first stress-free station all *elastic* energy is kinetic.
    for _ in range(3000):
        shell.advance(1)
        state = shell.state
        if state.layers[0, 0, 0] <= 0.:
            break
    else:
        pytest.fail("No stress-free point during unloading.")
    np.testing.assert_allclose(state.v[:, :2], -x[:, :2]*peak/np.sqrt(C*RHO), atol=4.e-8)
    np.testing.assert_allclose(state.layers[0, :, 3], p, atol=7.e-8)


def test_oblique_uniform_director_oscillation_checks_rotary_inertia_and_shear():
    # Hold the midsurface flat. A uniform tilt q has energy per area
    # kappa*G*t*|q|²/2 and inertia rho*t³/12 in either tangent direction.
    kappa = .7
    fixed = np.zeros((4, 6), dtype=bool)
    fixed[:, :3] = True
    rate = np.zeros((4, 6))
    rate[:, 3:5] = [3.e-5, -4.e-5]
    # An affine parallelogram has equal corner couples. A trapezoid
    # instead requires a separate check of the edge weights below.
    affine = RECT.copy()
    affine[:, 0] += .4*affine[:, 1]
    sheet = _shell(affine, fixed=fixed, initial_velocity=rate, shear_factor=kappa)
    x, y = affine[:, :2].T
    area = .5*np.sum(x*np.roll(y, -1) - y*np.roll(x, -1))
    expected = RHO*area*THICKNESS**3/12
    assert sheet.mass[:, 1].sum() == pytest.approx(expected)
    omega = np.sqrt(12*kappa*(E/2.5)/(RHO*THICKNESS**2))
    phase = 2*np.arcsin(.5*omega*DT)
    for n in (11, 38, 79):
        sheet.advance(n-sheet.increment)
        q = DT*np.sin(n*phase)/np.sin(phase)
        np.testing.assert_allclose(sheet.state.u[:, 3:5], rate[:, 3:5]*q,
                                   rtol=1.e-7, atol=1.e-14)
        assert sheet.state.energy["plastic_work"] == 0.


def test_trapezoid_shear_distributes_torque_by_the_four_edge_chords():
    kappa = .7
    velocity = np.zeros((4, 6))
    velocity[:, 3:5] = [.03, -.04]
    fixed = np.zeros((4, 6), dtype=bool)
    fixed[:, :3] = True
    step = _shell(SKEW, fixed=fixed, initial_velocity=velocity, shear_factor=kappa)
    step.advance(1)
    d = np.array([.03*DT, -.04*DT, 1.])
    d /= np.linalg.norm(d)
    edge = np.roll(SKEW, -1, axis=0) - SKEW
    chords = .5*(edge[:2, :2]-edge[2:, :2])
    # Resolve a uniform shear resultant into two chord loads.
    xy = d[:2]
    volume = np.linalg.det(chords)*THICKNESS
    a, b = np.linalg.solve(chords.T, (E/2.5)*kappa*volume*xy)
    pair = edge*np.array([a, b, -a, -b])[:, None]/4
    expected = pair+np.roll(pair, 1, axis=0)
    expected -= np.outer(expected @ d, d)
    reaction = -step.mass[:, 1, None]*step.state.a[:, 3:]
    np.testing.assert_allclose(reaction, expected, rtol=1.e-9, atol=1.e-13)
    couples = np.cross(d, reaction)
    total = (E/2.5)*kappa*volume*np.cross(d, [*xy, 0.])
    np.testing.assert_allclose(couples.sum(axis=0), total, rtol=1.e-10, atol=1.e-13)
