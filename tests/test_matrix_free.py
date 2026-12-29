# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Matrix-free research controls. Small meshes suffice to test shared-node sums."""

from dataclasses import replace
import json
import sys

import numpy as np
import pytest

pytest.importorskip("dolfinx")
from agentfem.mechanics._matrix_free import Elasticity
from validation.portability import verify_matrix_free as check


@pytest.fixture(params=["cpu", "torch-cpu"])
def device(request):
    if request.param == "torch-cpu":
        pytest.importorskip("torch")
    return request.param


@pytest.mark.parametrize("element", ["tet4", "hex8"])
def test_sparse_action_solve_and_independent_objective_differences(device, element):
    result = check.qualify(element=element, device=device, n=2, loads=3, shards=2)
    assert result["status"] == "passed" and result["extra_interface_nodes"] > 0
    assert max(result["max_abs"].values()) < 1.e-9
    assert max(result["residual_norm"]) < 1.e-9
    directions = result["derivatives"]["directions"]
    assert set(directions) == {"force", "stiffness_factor", "prescribed"}
    assert all(abs(d["difference"]) > 1.e-6 for d in directions.values())


def test_exact_extension_mixed_with_zero_load_and_support_translation(device):
    xyz, cells, law, fixed, force, scale, lift = check.problem("hex8", 1, 3)
    xyz[:, 2] = np.round(xyz[:, 2])  # Two unit cubes.
    law = replace(law, poisson=0.)
    op = Elasticity(xyz, cells, law, fixed, device=device, shards=2)
    scale[:] = 1.
    force[:] = lift[:] = 0.
    eps = .012
    force[1, xyz[:, 0] == 2., 0] = law.young*eps/4.
    force[1, 0, 1] = .04  # Applied on a support, only the reaction changes.
    shift = np.array([.03, -.02, .01])
    lift[2, xyz[:, 0] == 0.] = shift
    data = tuple(map(op.upload, (force, scale, lift)))
    result = op.solve(*data)
    expected = np.stack([0.*xyz, xyz*[eps, 0., 0.], shift+0.*xyz])
    np.testing.assert_allclose(check._host(result.displacement), expected, atol=1.e-12)
    np.testing.assert_allclose(check._host(result.reaction).sum(axis=1), -force.sum(axis=1), atol=1.e-11)
    np.testing.assert_allclose(check._host(op.energy(result.displacement, data[1])),
                               [0., law.young*eps**2, 0.], atol=1.e-15)
    iterations = check._host(result.iterations)
    assert iterations[0] == 0 and (iterations[1:] > 0).all()
    # A column's stopping rule and answer are independent of its neighbors.
    for i in range(3):
        solo = op.solve(data[0][i:i+1], data[1], data[2][i:i+1])
        np.testing.assert_allclose(check._host(solo.displacement)[0], expected[i], atol=1.e-12)


@pytest.mark.parametrize("element", ["tet4", "hex8"])
def test_independent_load_scales_and_physical_residual(device, element):
    xyz, cells, law, fixed, load, scale, lift = check.problem(element, 1, 1)
    op = Elasticity(xyz, cells, law, fixed, device=device, shards=2)
    reference = check.Reference(xyz, cells, law, fixed)
    expected = reference.solve(load, scale, lift)
    internal = (reference.assemble(scale) @ expected.ravel()).reshape(expected.shape)
    amplitudes = np.array([1.e-170, 1., 1.e170, 0.])[:, None, None]
    force, imposed = amplitudes*load, amplitudes*lift
    # A much larger support force must not set the scale of a free solve.
    force[0, fixed] = 1.e170
    inputs = tuple(map(op.upload, (force, scale, imposed)))
    result = op.solve(*inputs)
    u, reaction = map(check._host, (result.displacement, result.reaction))
    for i, factor in enumerate(amplitudes[:-1, 0, 0]):
        np.testing.assert_allclose(u[i]/factor, expected[0], atol=1.e-11, rtol=1.e-10)
        if i:
            np.testing.assert_allclose(reaction[i, fixed]/factor, internal[0, fixed], atol=1.e-10)
    assert not u[-1].any() and not reaction[-1].any()
    assert (check._host(result.iterations)[:-1] > 0).all()
    free = (check._host(op.matvec(result.displacement, inputs[1])) - force)[:, ~fixed]
    np.testing.assert_allclose(check._host(result.residual_norm),
                               np.hypot.reduce(free, axis=1), atol=0., rtol=1.e-13)
    # A short budget must fail even when every physical squared norm is zero.
    tiny = (inputs[0][:1], inputs[1])
    with pytest.raises(ArithmeticError, match="true residual"):
        op.solve(*tiny, maxiter=1)
    accepted = op.solve(*tiny, atol=1.e-160)
    assert check._host(accepted.iterations)[0] == 0
    np.testing.assert_allclose(check._host(accepted.residual_norm),
                               np.hypot.reduce(force[0, ~fixed]), atol=0., rtol=1.e-14)


def test_torch_tiny_adjoint_matches_physical_pullback():
    torch = pytest.importorskip("torch")
    xyz, cells, law, fixed, load, scale, lift = check.problem("tet4", 1, 1)
    op = Elasticity(xyz, cells, law, fixed, device="torch-cpu", shards=2)
    data = tuple(op.upload(a).requires_grad_() for a in (load, scale, lift))
    answer = op.differentiable_solve(*data)
    control = op.upload(np.random.default_rng(451).normal(size=load.shape))
    ordinary = torch.autograd.grad(answer, data, control, retain_graph=True)
    tiny = torch.autograd.grad(answer, data, control*1.e-170)
    for actual, expected in zip(tiny, ordinary, strict=True):
        assert expected.abs().max() > 1.e-5
        torch.testing.assert_close(actual/1.e-170, expected, rtol=1.e-9, atol=1.e-11)


@pytest.mark.parametrize("element", ["tet4", "hex8"])
@pytest.mark.parametrize("joint", ["point", "edge"])
def test_piecewise_rigid_motion_requires_joint_restraint(device, element, joint):
    xyz, cells, law, *_ = check.problem(element, 1, 1)
    first = np.vstack((np.zeros(3), np.eye(3))) if element == "tet4" else np.round(xyz[cells[0]])
    second = -first[:, [0, 2, 1]] if joint == "point" else first*[1., -1., -1.]
    xyz, inverse = np.unique(np.vstack((first, second)), axis=0, return_inverse=True)
    cells = inverse.reshape(2, -1)
    fixed = np.zeros_like(xyz, dtype=bool)
    fixed[cells[0]] = True
    op = Elasticity(xyz, cells, law, fixed, device=device, shards=2)
    scale = op.upload(np.ones(2))
    rotation = np.cross([1., 0., 0.], xyz)
    rotation[fixed] = 0.
    assert rotation.any()
    np.testing.assert_allclose(check._host(op.matvec(op.upload(rotation[None]), scale)),
                               0., atol=1.e-12)
    # A nonzero, compatible load can converge despite a nonunique solution.
    u = np.where(fixed, 0., .01*xyz)[None]
    force = op.matvec(op.upload(u), scale)
    assert check._host(force)[:, ~fixed].any()
    with pytest.raises(ValueError, match="rigid modes"):
        op.solve(force, scale)

    # At -y fix rotation about x. A point also permits rotation about y and z.
    fixed[(xyz == [0., -1., 0.]).all(axis=1), 2] = True
    if joint == "point":
        fixed[(xyz == [-1., 0., 0.]).all(axis=1), 1:] = True
    anchored = Elasticity(xyz, cells, law, fixed, device=device, shards=2)
    solution = anchored.solve(force, scale)
    np.testing.assert_allclose(check._host(solution.displacement), u, atol=1.e-12)


def test_jointly_braced_patches_and_single_missing_constraint(device):
    # Both nodes on the common edge are free. Neither patch is individually
    # anchored, but the joint and these seven support rows suffice together.
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                    [0., -1., 0.], [0., 0., -1.]])
    cells = np.array([[0, 1, 2, 3], [0, 1, 4, 5]])
    law = check.problem("tet4", 1, 1)[2]
    fixed = np.zeros_like(xyz, dtype=bool)
    fixed[2] = True
    fixed[3, :2] = True
    fixed[4, [0, 2]] = True
    force = np.random.default_rng(234).normal(size=(1, *xyz.shape))
    scale = np.array([1., 2.])
    oracle = check.Reference(xyz, cells, law, fixed)
    answer = oracle.solve(force, scale, np.zeros_like(force))
    op = Elasticity(xyz, cells, law, fixed, device=device, shards=2)
    result = op.solve(op.upload(force), op.upload(scale))
    np.testing.assert_allclose(check._host(result.displacement), answer, atol=1.e-11)
    fixed[4, 2] = False
    unstable = Elasticity(xyz, cells, law, fixed, device=device, shards=2)
    # Even zero load cannot certify uniqueness for the primal or adjoint.
    with pytest.raises(ValueError, match="rigid modes"):
        unstable.adjoint(result.displacement, op.upload(scale), op.upload(np.zeros_like(force)))


def test_many_patches_share_one_edge_without_unbounded_dense_setup():
    count = 65
    angles = np.arange(2*count)*np.pi/count
    outer = np.column_stack((np.zeros_like(angles), np.cos(angles), np.sin(angles)))
    xyz = np.vstack(([0., 0., 0.], [1., 0., 0.], outer))
    cells = np.column_stack((np.zeros(count, int), np.ones(count, int),
                             np.arange(2, len(xyz), 2), np.arange(3, len(xyz), 2)))
    law = check.problem("tet4", 1, 1)[2]
    fixed = np.ones_like(xyz, dtype=bool)
    fixed[:2] = False
    load = np.zeros((1, *xyz.shape))
    scale = np.ones(count)
    # Each cell can still rotate about its own outer edge. A large coupled
    # rank test is outside the workspace bound, even for a compatible load.
    unresolved = Elasticity(xyz, cells, law, fixed)
    with pytest.raises(ValueError, match="Cannot certify"):
        unresolved.solve(load, scale)
    # Independently restrained patches need no coupled rank test.
    fixed[0] = True
    op = Elasticity(xyz, cells, law, fixed)
    load[0, 1, 0] = 1.
    assert op.solve(load, scale).displacement[0, 1, 0] > 0.


@pytest.mark.parametrize("kind", ["tet4", "hex8"])
def test_split_and_single_large_actions_rigid_motion_and_reciprocity(device, kind):
    xyz, cells, law, fixed, _, scale, _ = check.problem(kind, 2, 2)
    single = Elasticity(xyz, cells, law, fixed, device=device)
    split = Elasticity(xyz, cells, law, fixed, device=device, shards=3)
    rng = np.random.default_rng(95)
    u = rng.normal(size=(3, *xyz.shape))*20.
    u[0] = [5., 2., 1.] + np.cross([9., 1., -8.], xyz)
    inputs = single.upload(u), single.upload(scale)
    force = check._host(single.matvec(*inputs))
    np.testing.assert_allclose(force[0], 0., atol=2.e-11)
    np.testing.assert_allclose(force.sum(axis=1), 0., atol=5.e-11)
    np.testing.assert_allclose(check._host(split.matvec(*inputs)), force, atol=1.e-11)
    assert np.sum(u[1]*force[2]) == pytest.approx(np.sum(u[2]*force[1]), rel=3.e-13)


def test_torch_energy_gradient_and_support_pullback():
    torch = pytest.importorskip("torch")
    xyz, cells, law, fixed, force, scale, lift = check.problem("tet4", 1, 2)
    op = Elasticity(xyz, cells, law, fixed, device="torch-cpu", shards=2)
    data = tuple(op.upload(a).requires_grad_() for a in (force, scale, lift))
    with pytest.raises(ValueError, match="differentiable_solve"):
        op.solve(*data)
    u = op.differentiable_solve(*data)
    energy = op.energy(u, data[1]).sum()
    (internal,) = torch.autograd.grad(energy, u, retain_graph=True)
    torch.testing.assert_close(internal, op.matvec(u, data[1]), rtol=2.e-13, atol=5.e-14)
    # On a constrained output, u_i is exactly the prescribed component.
    support = u[:, op.fixed].sum()
    df, ds, dg = torch.autograd.grad(support, data)
    assert not df.any() and not ds.any()
    torch.testing.assert_close(dg, op.fixed.expand_as(dg).to(dg.dtype))


def test_constraint_and_input_failures_do_not_publish_partial_solutions():
    xyz, cells, law, fixed, load, scale, lift = check.problem("hex8", 1, 2)
    op = Elasticity(xyz, cells, law, fixed)
    for value in (0., np.inf, np.nan, -.1):
        with pytest.raises(ValueError, match="positive"):
            op.solve(load, np.array([1., value]))
    with pytest.raises(ValueError, match="FP64"):
        op.matvec(load.astype(np.float32), scale)
    with pytest.raises(ValueError, match="prescribed"):
        op.solve(load, scale, np.ones_like(load))
    with pytest.raises(ArithmeticError, match="true residual"):
        op.solve(load, scale, lift, maxiter=1)
    assert np.max(op.solve(load, scale, lift).residual_norm) < 1.e-9
    with pytest.raises(ValueError, match="shards"):
        Elasticity(xyz, cells, law, fixed, shards=3)
    # Global rigid-mode rank would miss the second, unsupported body.
    detached = Elasticity(np.vstack((xyz, xyz+[0., 4., 0.])),
                          np.vstack((cells, cells+len(xyz))), law, np.vstack((fixed, fixed & False)))
    with pytest.raises(ValueError, match="rigid modes"):
        detached.solve(np.concatenate((load, load), axis=1), np.tile(scale, 2))


def test_explicit_missing_cuda_is_machine_readable(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(sys, "argv", ["verify_matrix_free.py", "--device", "cuda", "--shards", "2"])
    assert check.main() == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "failed" and result["code"] == "AFM-CUDA-UNAVAILABLE"


@pytest.mark.parametrize("shards", [1, 2])
def test_optional_real_cuda_devices(shards):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.device_count() < shards:
        pytest.skip(f"Requires {shards} actual CUDA devices")
    result = check.qualify(element="hex8", device="cuda", shards=shards, n=2, loads=3)
    assert result["devices"] == [f"cuda:{i}" for i in range(shards)]
