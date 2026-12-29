# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent spectral checks of the Barlat-Lian sheet return."""

import numpy as np
import pytest
from scipy.linalg import logm
from scipy.spatial.transform import Rotation

from agentfem.constitutive import BarlatLianPlasticity
from agentfem.constitutive._barlat_reference import plane_return


def sheet(**changes):
    ep = np.r_[0.0, np.geomspace(0.0001, 1.0, 110)]
    options = dict(
        young=206000.0,
        poisson=0.3,
        r0=1.79,
        r45=1.51,
        r90=2.27,
        exponent=6,
        plastic_strain=ep,
        yield_stress=565.32 * (0.007117 + ep) ** 0.2589,
    )
    return BarlatLianPlasticity(**(options | changes))


def spectral(law, s):
    record = law.as_dict()
    x, y, tau = s
    a, p, h, m = (record[k] for k in ("a", "p", "h", "exponent"))
    u, v = np.linalg.eigvalsh([[x, p * tau], [p * tau, h * y]])
    return (0.5 * (a * (u**m + v**m) + (2 - a) * (u - v) ** m)) ** (1 / m)


def normal(law, s):
    h = np.linalg.norm(s) * 1.0e-5
    u, v, w = [
        (spectral(law, s + d) - spectral(law, s - d)) / (2 * h) for d in h * np.eye(3)
    ]
    return np.array([[u, w / 2], [w / 2, v]])


@pytest.mark.parametrize(
    "m,ratios", [(6, (1.79, 1.51, 2.27)), (8, (0.65, 0.40, 0.77)), (6, (1, 1, 1))]
)
def test_measured_ratios(m, ratios):
    law = sheet(exponent=m, r0=ratios[0], r45=ratios[1], r90=ratios[2])
    for angle, expected in zip(np.deg2rad([0.0, 45.0, 90.0]), ratios):
        c, s = np.cos(angle), np.sin(angle)
        N = normal(law, np.array([c * c, s * s, c * s]))
        width = np.array([-s, c])
        assert width @ N @ width / (-N.trace()) == pytest.approx(expected, rel=2.0e-8)
    assert law.equivalent_stress(np.diag([1.0, 0.0])) == pytest.approx(1.0)
    assert law.equivalent_stress(np.zeros((2, 2))) == 0.0


LARGE = [
    np.array([[1.02, 0.005], [0.0, 1.01], [0.0, 0.0]]),
    np.array([[1.0, 0.07], [0.0, 0.99], [0.11, 0.01]]),
    np.array([[0.976, 0.0], [0.0, 1.034], [0.0, 0.0]]),
]


def check_point(law, T, old):
    original = old.copy()
    result = law.plane_stress(T, state_old=old)
    np.testing.assert_array_equal(old, original)
    z = result.state_new
    fp = z[:9].reshape(3, 3)
    F = result.deformation_gradient
    fe = F @ np.linalg.inv(fp)
    H = logm(fe.T @ fe) / 2
    nu = law.poisson
    M = law.young / (1 + nu) * (H + np.trace(H) * nu / (1 - 2 * nu) * np.eye(3))
    assert abs(M[2, 2]) < 1.0e-7
    np.testing.assert_allclose(fe.T @ result.first_piola @ fp.T, M, atol=2.0e-7)
    assert np.linalg.det(fp) == pytest.approx(1.0, abs=1.0e-12)
    dp = z[9] - old[9]
    assert dp > 0.0
    s = M[[0, 1, 0], [0, 1, 1]]
    data = law.as_dict()
    assert spectral(law, s) == pytest.approx(
        np.interp(z[9], data["plastic_strain"], data["yield_stress"]), rel=1.0e-8
    )
    D = logm(fp @ np.linalg.inv(old[:9].reshape(3, 3)))
    np.testing.assert_allclose(D[:2, :2], dp * normal(law, s), atol=1.0e-9)
    np.testing.assert_allclose(np.sum(D * M), dp * spectral(law, s), rtol=1.0e-8)

    def load(t):
        return law.plane_stress(t, state_old=old).first_piola[:, :2].ravel()

    delta = 1.0e-6
    fd = np.column_stack(
        [
            (load(T + d) - load(T - d)) / (2 * delta)
            for d in delta * np.eye(6).reshape(6, 3, 2)
        ]
    )
    assert np.linalg.norm(fd - result.tangent) / np.linalg.norm(fd) < 1.0e-6
    return result


@pytest.mark.parametrize("m", [6, 8])
@pytest.mark.parametrize("T", LARGE)
def test_full_endpoint_and_portable_parity(m, T):
    law = sheet(exponent=m)
    old = law.state_schema.initial_state()
    trial = check_point(law, T, old)
    portable = plane_return(law, T, old)
    np.testing.assert_allclose(
        portable[:6], trial.first_piola[:, :2].ravel(), atol=2.0e-7
    )
    np.testing.assert_allclose(
        portable[6:42], trial.tangent.ravel(), rtol=1.0e-7, atol=1.0e-5
    )
    np.testing.assert_allclose(portable[42:52], trial.state_new, atol=2.0e-12)
    Q = Rotation.from_rotvec([1.4, 0.5, -0.3]).as_matrix()
    rotated = law.plane_stress(Q @ T)
    np.testing.assert_allclose(rotated.first_piola, Q @ trial.first_piola, atol=2.0e-7)
    np.testing.assert_allclose(rotated.state_new, trial.state_new, atol=2.0e-12)


def test_native_needs_no_retry_for_original_three_failures(monkeypatch):
    native = pytest.importorskip("agentfem._hill_surface")
    if not hasattr(native, "barlat"):
        pytest.skip("Rebuild optional native extension")
    from agentfem.constitutive import _barlat_reference

    monkeypatch.setattr(
        _barlat_reference, "plane_return", lambda *a: pytest.fail("Native rejected")
    )
    law = sheet()
    for T in LARGE:
        assert law.plane_stress(T).state_new[9] > 0.025


def test_nonproportional_history_elastic_unload_and_failed_trial():
    law = sheet()
    z = law.state_schema.initial_state()
    for T in LARGE:
        z = check_point(law, T, z).state_new
    previous = z.copy()
    with pytest.raises(ValueError, match="Degenerate"):
        law.plane_stress(np.zeros((3, 2)), state_old=z)
    np.testing.assert_array_equal(z, previous)
    unloaded = law.plane_stress(z[:9].reshape(3, 3)[:, :2], state_old=z)
    np.testing.assert_allclose(unloaded.first_piola, 0.0, atol=1.0e-7)
    np.testing.assert_array_equal(unloaded.state_new, z)
    assert law.plastic_work_density(z[9]) > 0.0


@pytest.mark.parametrize(
    "param",
    [
        dict(r0=0),
        dict(r90=-1.0),
        dict(r45=np.nan),
        dict(exponent=7),
        dict(poisson=0.5),
        dict(yield_stress=[1.0]),
    ],
)
def test_invalid_inputs(param):
    with pytest.raises(ValueError):
        sheet(**param)


def test_just_above_yield_reentry_and_perfect_plasticity():
    # Construct an elastic uniaxial trial 5e-15 E above yield.
    law = sheet(young=200000.0, plastic_strain=(0.0, 0.02), yield_stress=(200.0, 200.0))
    e = 0.001 + 5.0e-15
    t = np.diag(np.exp([e, -0.3 * e, -0.3 * e]))[:, :2]
    result = law.plane_stress(t)
    assert 0 < result.state_new[9] < 1.0e-13
    replay = law.plane_stress(t, state_old=result.state_new)
    np.testing.assert_allclose(
        replay.state_new, result.state_new, atol=1.0e-13, rtol=0.0
    )
    ref = plane_return(law, t, law.state_schema.initial_state())
    assert 0 < ref[51] < 1.0e-13


def test_flat_shell_patch_rollback_and_restart(tmp_path):
    from mpi4py import MPI
    from agentfem import mesh, models, operators, studies

    grid = mesh.mapped_grid(
        axes=([0.0, 0.5, 1.0], [0.0, 1.0]),
        cell_type="quadrilateral",
        mapping=lambda xy: np.vstack((xy, 0 * xy[0])),
        comm=MPI.COMM_SELF,
    )

    def patch(**options):
        model = models.create(
            study=studies.static_solid(dimension=3, assumption="shell"), mesh=grid
        )
        model.material(
            sheet(
                young=200000.0,
                plastic_strain=(0.0, 1.0),
                yield_stress=(200.0, 1200.0),
                **options,
            )
        )
        return operators.plastic_shell(model, thickness=0.2, layers=2)

    shell = patch()
    # Exact one-step uniaxial solution: log stretches = elastic + dp * flow.
    dp = 0.06
    stress = 200.0 + 1000.0 * dp
    e = stress / 200000.0
    x = np.exp(e + dp)
    y = np.exp(-0.3 * e - dp * 1.79 / 2.79)
    shell.displacement.interpolate(
        lambda a: np.vstack(((x - 1) * a[0], (y - 1) * a[1], 0.0 * a[0]))
    )
    shell.refresh(time=1.0, dt=1.0)
    shell.section.commit()
    state = shell.section.snapshot()
    for layer in shell.section.layers:
        np.testing.assert_allclose(
            layer.committed["equivalent_plastic_strain"].values, dp, atol=2.0e-12
        )
    expected = np.zeros(12)
    expected[0] = 0.2 * stress / x
    np.testing.assert_allclose(
        state["resultants"].reshape(-1, 12),
        np.tile(expected, (state["resultants"].size // 12, 1)),
        atol=1.0e-8,
    )
    bad = np.zeros((shell.section.reference_field.point_count, 2, 3, 3))
    with pytest.raises(RuntimeError, match="rejected collectively"):
        shell.section.update(bad, time=2.0, dt=1.0)
    for key, value in state.items():
        np.testing.assert_array_equal(shell.section.snapshot()[key], value)
    path = tmp_path / "layers.npz"
    shell.section.save(path)
    other = patch()
    other.section.load(path)
    for key, value in state.items():
        np.testing.assert_array_equal(other.section.snapshot()[key], value)
    with pytest.raises((RuntimeError, ValueError), match="material|identity"):
        patch(exponent=8).section.load(path)


def test_mixed_batch_keeps_material_and_lane_order(monkeypatch):
    native = pytest.importorskip("agentfem._hill_surface")
    if not hasattr(native, "barlat"):
        pytest.skip("Rebuild optional native extension")
    actual = native.barlat
    law = sheet()
    gradients = np.array(
        [np.column_stack((t, np.cross(t[:, 0], t[:, 1]))) for t in LARGE]
    )
    history = np.tile(law.state_schema.initial_state(), (3, 1))
    reference = law._integrate(gradients, history)

    def partial(f, z, ep, sy, out, *args):
        actual(f, z, ep, sy, out, *args)
        out[1, :52] = np.nan
        out[1, 52] = 0.0

    monkeypatch.setattr(native, "barlat", partial)
    for a, b in zip(law._integrate(gradients, history), reference):
        np.testing.assert_allclose(a, b, atol=2.0e-6, rtol=1.0e-8)


def test_bad_history_cannot_be_silently_projected_to_plane():
    law = sheet()
    z = law.state_schema.initial_state()
    z[2] = 0.001
    with pytest.raises(ValueError, match="aligned"):
        law.plane_stress(LARGE[0], state_old=z)
    with pytest.raises(ValueError, match="real"):
        law.plane_stress(LARGE[0] + 1j)
    with pytest.raises(ValueError, match="symmetric"):
        law.equivalent_stress([[1.0, 2.0], [0.0, 1.0]])


def test_equal_principal_stresses_and_units():
    T = np.diag([1.04, 1.04, 1.0])[:, :2]
    params = dict(r0=1.0, r45=1.0, r90=1.0, exponent=8, plastic_strain=(0.0, 1.0))
    a = sheet(**params, young=70000.0, yield_stress=(100.0, 250.0)).plane_stress(T)
    b = sheet(**params, young=70.0e9, yield_stress=(100.0e6, 250.0e6)).plane_stress(T)
    np.testing.assert_allclose(a.state_new, b.state_new, atol=1.0e-12)
    np.testing.assert_allclose(a.first_piola, b.first_piola / 1.0e6, atol=1.0e-7)
    np.testing.assert_allclose(a.tangent, b.tangent / 1.0e6, atol=1.0e-6)
    assert a.first_piola[0, 0] == pytest.approx(a.first_piola[1, 1])


def test_material_assignment_rotates_stress_tangent_and_restart(tmp_path):
    from agentfem import materials, mesh, models, operators, studies
    from mpi4py import MPI

    frame = materials.MaterialFrame.from_angle(31.0)
    q = frame.basis.copy()
    grid = mesh.mapped_grid(
        axes=([0.0, 1.0], [0.0, 1.0]),
        cell_type="quadrilateral",
        mapping=lambda xy: np.vstack((xy, 0.0 * xy[0])),
        comm=MPI.COMM_SELF,
    )

    def section(angle):
        model = models.create(
            study=studies.static_solid(dimension=3, assumption="shell"), mesh=grid
        )
        model.material(sheet(), orientation=angle)
        return operators.plastic_shell(model, thickness=0.25, layers=2).section

    oriented = section(frame)
    frame.basis[:] = np.eye(2)
    count = oriented.reference_field.point_count
    z = None
    for step, t in enumerate(LARGE[:2], 1):
        f = np.broadcast_to(
            np.column_stack((t, np.cross(t[:, 0], t[:, 1]))), (count, 2, 3, 3)
        )
        oriented.update(f, time=float(step), dt=1.0)
        oriented.commit()
        result = sheet().plane_stress(t @ q, state_old=z)
        z = result.state_new
        fields = oriented.snapshot()
        P = fields["resultants"].reshape(-1, 2, 3, 2)
        A = fields["tangent"].reshape(-1, 12, 12)
        D = np.kron(np.eye(3), q.T)
        np.testing.assert_allclose(
            P[:, 0],
            np.tile(0.25 * result.first_piola[:, :2] @ q.T, (count, 1, 1)),
            atol=1.0e-7,
        )
        np.testing.assert_allclose(
            A[:, :6, :6],
            np.tile(0.25 * D.T @ result.tangent @ D, (count, 1, 1)),
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            fields["F"].reshape(-1, 3, 3)[:, :, :2], np.tile(t, (count * 2, 1, 1))
        )
    path = tmp_path / "oriented.npz"
    oriented.save(path)
    section(materials.MaterialFrame.from_angle(31.0)).load(path)
    with pytest.raises((ValueError, RuntimeError), match="material|identity"):
        section(materials.MaterialFrame.from_angle(32.0)).load(path)
    with pytest.raises(ValueError, match="fixed 2D"):
        section(materials.MaterialFrame.from_angle(20.0, evolution="convected"))
    with pytest.raises(TypeError, match="one frame"):
        materials.oriented(oriented.material, frame)


@pytest.mark.parametrize("m", [6, 8])
@pytest.mark.parametrize("sign", [-1, 1])
def test_biaxial_step_across_hardening_knots_and_plateau(m, sign):
    # For r=1 the equibiaxial stress is the current yield strength,
    # and the flow direction is ±diag(1/2,1/2,-1). The stretches commute.
    law = sheet(
        r0=1.0,
        r45=1.0,
        r90=1.0,
        exponent=m,
        plastic_strain=(0.0, 0.02, 0.05, 0.1),
        yield_stress=(155.0, 205.0, 240.0, 317.0),
    )
    p = 0.25
    sigma = sign * 317.0
    e = sigma / law.young
    log_stretch = 0.5 * sign * p + (1 - law.poisson) * e
    t = np.exp(log_stretch) * np.eye(3)[:, :2]
    response = law.plane_stress(t)
    np.testing.assert_allclose(response.state_new[9], p, atol=2.0e-12, rtol=0.0)
    np.testing.assert_allclose(
        response.deformation_gradient[2, 2],
        np.exp(-sign * p - 2 * law.poisson * e),
        atol=2.0e-12,
        rtol=0.0,
    )
    tau = response.first_piola @ response.deformation_gradient.T
    np.testing.assert_allclose(tau, np.diag([sigma, sigma, 0.0]), atol=1.0e-7, rtol=0.0)


def test_sheet_rejects_length_changing_reference_basis():
    from agentfem import materials

    with pytest.raises(ValueError, match="lengths|orthonormal"):
        materials.oriented(
            sheet(), materials.MaterialFrame("scaled", np.eye(2) * 1.000001)
        )


def test_normal_anisotropy_recovers_hosford_for_rotated_stress():
    # Equal r values retain thickness anisotropy while removing azimuth dependence.
    r = 1.77
    law = sheet(r0=r, r45=r, r90=r)
    a, b = 310.0, -128.0
    q = ((a**6 + b**6 + r * (a - b)**6) / (1 + r)) ** (1 / 6)
    for angle in np.deg2rad([0, 13, 45, 67, 90]):
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, -s], [s, c]])
        stress = rot @ np.diag([a, b]) @ rot.T
        assert law.equivalent_stress(stress) == pytest.approx(q, rel=2e-13)


@pytest.mark.parametrize("scale", [1.0e-22, 1.0, 1.0e22])
def test_shear_roundoff_is_relative_and_transpose_invariant(scale):
    law = sheet()
    s = scale * np.array([[1., 0.5], [np.nextafter(0.5, 1.), 0.]])
    assert law.equivalent_stress(s) == law.equivalent_stress(s.T)
    s[1, 0] += 1e-10 * scale
    with pytest.raises(ValueError, match="symmetric"):
        law.equivalent_stress(s)
