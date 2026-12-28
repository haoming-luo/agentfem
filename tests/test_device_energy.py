# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent FP64 finite-strain controls for the private energy experiment."""

import os
import sys

import numpy as np
import pytest

from agentfem import learning
from agentfem.dependencies import CudaUnavailable, OptionalDependencyError
from agentfem.learning._device_energy import DeviceEnergy, PointwiseMLPEnergy
from validation.portability.verify_device_energy import qualify


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


@pytest.fixture
def law():
    pytest.importorskip("dolfinx")
    from agentfem.constitutive.hyperelasticity import mooney_rivlin
    return mooney_rivlin(shear_modulus=12., first_invariant_fraction=.53, bulk_modulus=38.)


def test_private_only_and_optional_torch(monkeypatch):
    assert not {"DeviceEnergy", "PointwiseMLPEnergy"}.intersection(learning.__all__)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(OptionalDependencyError, match="torch"):
        DeviceEnergy(None, None)
    with pytest.raises(CudaUnavailable):
        qualify("cuda")
    with pytest.raises(ValueError):
        qualify("automatic")


def test_physics_element_duality_and_learning(torch, law):
    report = qualify("cpu")
    assert not report["cuda_verified"]
    assert report["fit"]["ratio"] < .05
    assert report["max_abs"]["element_gradient"] < 2.e-12
    assert report["max_abs"]["element_action"] < 2.e-12
    assert report["weight_sensitivity"] > 0.
    assert report["mlp"]["max_abs"]["element_action"] < 2.e-12
    assert report["mlp"]["weight_sensitivity"] > 0.


def test_reference_constraints_and_tiny_shear(torch, law):
    rng = np.random.default_rng(811)
    weights = torch.tensor(rng.normal(size=(11, 4)))
    model = DeviceEnergy(law, weights)
    f = torch.eye(3, dtype=torch.float64).repeat(4, 1, 1)
    h = torch.tensor(rng.normal(size=f.shape))
    response = model.evaluate(f, h).checked()
    assert not response.first_piola.count_nonzero() and not response.energy.count_nonzero()
    trace = h.diagonal(dim1=1, dim2=2).sum(dim=1)
    target = (law.mu*(h+h.transpose(1, 2))
              + (law.bulk_modulus - 2.*law.mu/3.)*trace[:, None, None]*f)
    torch.testing.assert_close(response.tangent_action, target, rtol=2.e-13, atol=2.e-13)
    f[:, 0, 1] = torch.tensor([0., 1.e-13, 1.e-10, 1.e-8], dtype=torch.float64)
    result = model.evaluate(f).checked()
    torch.testing.assert_close(result.energy, .5*law.mu*f[:, 0, 1]**2, rtol=2.e-13, atol=0.)
    torch.testing.assert_close(result.first_piola[:, 0, 1], law.mu*f[:, 0, 1], rtol=2.e-13, atol=0.)
    assert result.tangent_action is None and not f.requires_grad


def test_double_rotations_repeated_stretches_and_material_symmetry(torch, law):
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(66)
    stretches = np.array([[.5, .5, .5], [2., 2., 2.], [.5, 1., 2.], [1.14, 1.14, .76]])
    f = torch.diag_embed(torch.tensor(stretches))
    h = torch.tensor(rng.normal(size=f.shape))
    left, right = torch.tensor(Rotation.from_rotvec(rng.normal(size=(8, 3))).as_matrix()).chunk(2)
    weights = torch.tensor(rng.normal(size=(5, 4)))
    net = DeviceEnergy(law, weights)
    control = DeviceEnergy(law, torch.zeros_like(weights)).evaluate(f).checked()
    original = net.evaluate(f, h).checked()
    assert (original.energy >= control.energy).all()
    current = left @ f @ right
    moved = net.evaluate(current, left @ h @ right).checked()
    torch.testing.assert_close(moved.energy, original.energy, rtol=2.e-12, atol=1.e-11)
    for a, b in ((moved.first_piola, original.first_piola),
                 (moved.tangent_action, original.tangent_action)):
        torch.testing.assert_close(a, left @ b @ right, rtol=3.e-12, atol=1.e-10)
    moment = moved.first_piola @ current.transpose(1, 2)
    torch.testing.assert_close(moment, moment.transpose(1, 2), rtol=1.e-12, atol=1.e-11)
    for i in range(len(f)):
        single = net.evaluate(current[i:i+1], (left @ h @ right)[i:i+1])
        torch.testing.assert_close(single.tangent_action[0], moved.tangent_action[i],
                                   rtol=2.e-12, atol=1.e-11)


@pytest.mark.parametrize("tracked", [False, True])
def test_live_strided_inputs_and_no_host_conversion(torch, law, tracked, monkeypatch):
    # Resolve the gradient implementation before restricting host operations.
    rng = np.random.default_rng(501)
    weights = torch.tensor(rng.normal(size=(4, 7))).T.requires_grad_()
    model = DeviceEnergy(law, weights)
    f = torch.tensor(np.eye(3)+.05*rng.normal(size=(8, 3, 3))).transpose(1, 2)
    f.requires_grad_(tracked)
    direction = torch.tensor(rng.normal(size=f.shape))
    control = model.evaluate(f, direction, differentiable=False)
    assert not control.first_piola.requires_grad and not control.tangent_action.requires_grad
    addr = f.data_ptr()
    energy = model._energy

    def check(value):
        assert value.data_ptr() == addr and value.stride() == f.stride()
        if tracked:
            assert value is f
        return energy(value)

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected host observation or tensor conversion")

    with monkeypatch.context() as patch:
        patch.setattr(model, "_energy", check)
        for method in ("cpu", "numpy", "tolist", "item", "__bool__", "to", "clone"):
            patch.setattr(torch.Tensor, method, forbidden)
        patch.setattr(torch, "tensor", forbidden)
        patch.setattr(torch, "as_tensor", forbidden)
        trial = model.evaluate(f, direction)
    trial.checked()
    assert model.weights is weights and f.requires_grad == tracked
    assert trial.first_piola.device == f.device == trial.tangent_action.device
    assert f.grad is None and weights.grad is None
    torch.testing.assert_close(trial.tangent_action, control.tangent_action)
    assert trial.energy.requires_grad and trial.tangent_action.requires_grad


def test_differentiate_through_tangent_action(torch, law):
    rng = np.random.default_rng(1021)
    w = torch.tensor(rng.normal(size=(5, 4)), requires_grad=True)
    f = torch.tensor(np.eye(3)+.08*rng.normal(size=(3, 3, 3)), requires_grad=True)
    h = torch.tensor(rng.normal(size=f.shape), requires_grad=True)
    v = torch.tensor(rng.normal(size=h.shape))
    model = DeviceEnergy(law, w)
    objective = (model.evaluate(f, h).checked().tangent_action * v).sum()
    df, dw, dh = torch.autograd.grad(objective, (f, w, h))
    torch.testing.assert_close(dh, model.evaluate(f, v).checked().tangent_action, rtol=1.e-12, atol=2.e-12)
    for variable, derivative in (("weight", dw), ("gradient", df)):
        assert derivative.abs().max() > 1.e-5
        step = 2.e-6
        delta = torch.tensor(rng.normal(size=derivative.shape))
        delta /= delta.norm()
        values = []
        for eps in (-step, step):
            trial = DeviceEnergy(law, w+eps*delta) if variable == "weight" else model
            gradient = f if variable == "weight" else f+eps*delta
            action = trial.evaluate(gradient, h, differentiable=False).checked().tangent_action
            values.append(float((v*action).sum()))
        fd = (values[1]-values[0])/(2.*step)
        assert fd == pytest.approx(float((derivative*delta).sum()), rel=2.e-7, abs=3.e-7)


def test_bad_rows_invalid_weights_and_retry(torch, law):
    w = torch.full((5, 4), .31, dtype=torch.float64)
    net = DeviceEnergy(law, w)
    trial = torch.eye(3, dtype=torch.float64).repeat(9, 1, 1)
    h = torch.ones_like(trial)
    clean = net.evaluate(trial, h).checked()
    invalid = trial.clone()
    invalid[1:7, 1, 1] = torch.tensor([-1., 0., .4999, 2.001, np.nan, np.inf], dtype=torch.float64)
    invalid[7, 0, 1] = 1.9  # Unit determinant but excessive principal stretch.
    h[8, 1, 2] = float("nan")
    failed = net.evaluate(invalid, h)
    assert not failed.ok and failed.valid.tolist() == [True] + [False]*8
    with pytest.raises(ValueError, match="Rejected"):
        failed.checked()
    for field in (failed.energy, failed.first_piola, failed.tangent_action):
        assert field[0].isfinite().all() and field[1:].isnan().all()
    h.fill_(1.)
    w[1, 2] = float("inf")
    assert not net.evaluate(trial).valid.any()
    w[1, 2] = .31
    torch.testing.assert_close(net.evaluate(trial, h).checked().tangent_action, clean.tangent_action)
    trial[:, 1, 1] = 1.12
    baseline = net.evaluate(trial).checked()
    w.fill_(.7)
    assert (net.evaluate(trial).checked().energy > baseline.energy).all()


def test_reject_mixed_precision_measure_shapes_and_inference(torch, law):
    from agentfem.constitutive.hyperelasticity import mooney_rivlin_plane_stress
    w = torch.ones((2, 4), dtype=torch.float64)
    f = torch.eye(3, dtype=torch.float64)[None]
    for malformed in (w.float(), w[:, :3], w[:0], w.numpy(), w.to_sparse()):
        with pytest.raises(ValueError, match="FP64"):
            DeviceEnergy(law, malformed)
    membrane = mooney_rivlin_plane_stress(shear_modulus=12., first_invariant_fraction=.53)
    with pytest.raises(TypeError, match="three-dimensional"):
        DeviceEnergy(membrane, w)
    net = DeviceEnergy(law, w)
    for bad in (f.float(), f[0], f[:0], f.numpy(), f[:, :2], f.to("meta")):
        with pytest.raises(ValueError):
            net.evaluate(bad)
        with pytest.raises(ValueError):
            net.evaluate(f, bad)
    with pytest.raises(ValueError, match="match"):
        net.evaluate(f, f.repeat(2, 1, 1))
    with torch.inference_mode(), pytest.raises(ValueError, match="autograd"):
        net.evaluate(f)
    with torch.no_grad():
        assert net.evaluate(f, differentiable=False).checked().ok


@pytest.fixture
def mlp(torch):
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(361)
        return nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 1)).double()


def test_mlp_matches_native_module_and_keeps_local_parameter_derivatives(torch, law, mlp):
    # Deliberately use a separate layout. Only state_dict supplies values.
    nn = torch.nn
    template = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 1)).double()
    state = mlp.state_dict(keep_vars=True)
    net = PointwiseMLPEnergy(law, template, dict(reversed(list(state.items()))))
    assert all(w is p for w, p in zip(net.weights, mlp.parameters(), strict=True))
    rng = np.random.default_rng(152)
    f = torch.tensor(np.eye(3)+.09*rng.normal(size=(8, 3, 3)), requires_grad=True)
    h = torch.tensor(rng.normal(size=f.shape))
    c = (f.transpose(1, 2) @ f) * torch.linalg.det(f).pow(-2./3.)[:, None, None]
    i1 = c.diagonal(dim1=1, dim2=2).sum(1)
    i2 = .5*(i1.square()-c.square().sum(dim=(1, 2)))
    x = torch.stack((i1-3., i2-3., (torch.linalg.det(f)-1.).square()), dim=1)
    matrix = torch.tensor([law.c10, law.c01, .5*law.bulk_modulus], dtype=f.dtype)
    energy = x @ matrix + law.mu*x.square().sum(dim=1)*mlp(x)[:, 0].square()
    pk1, = torch.autograd.grad(energy.sum(), f, create_graph=True)
    action, = torch.autograd.grad(pk1, f, h, create_graph=True)
    result = net.evaluate(f, h).checked()
    for actual, expected in ((result.energy, energy), (result.first_piola, pk1),
                             (result.tangent_action, action)):
        torch.testing.assert_close(actual, expected, rtol=2.e-12, atol=1.e-11)
    # A loss at one material point cannot depend on the other seven.
    for actual, expected in zip(torch.autograd.grad(result.tangent_action[2].sum(), (f, *net.weights)),
                                torch.autograd.grad(action[2].sum(), (f, *net.weights)), strict=True):
        torch.testing.assert_close(actual, expected, rtol=3.e-11, atol=1.e-10)
        assert actual.abs().max() > 1.e-6
        if actual.shape == f.shape:
            assert not actual[:2].count_nonzero() and not actual[3:].count_nonzero()
    alone = net.evaluate(f[2:3], h[2:3]).checked()
    torch.testing.assert_close(alone.tangent_action[0], result.tangent_action[2])


def test_mlp_uses_only_live_state_and_rejects_bad_parameters(torch, law, mlp, monkeypatch):
    state = mlp.state_dict()

    def forbidden(*args, **kwargs):
        raise AssertionError("An external callback or file loader was invoked")

    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(mlp, "state_dict", forbidden)
    monkeypatch.setattr(mlp, "load_state_dict", forbidden)
    net = PointwiseMLPEnergy(law, mlp, state)
    monkeypatch.setattr(mlp, "forward", forbidden)
    monkeypatch.setattr(mlp[0], "forward", forbidden)
    f = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
    f[1, 0, 0] = 1.31
    h = torch.ones_like(f)
    control = DeviceEnergy(law, torch.zeros((1, 4), dtype=f.dtype)).evaluate(f, h)
    base = net.evaluate(f, h).checked()
    assert not base.energy[0] and not base.first_piola[0].count_nonzero()
    torch.testing.assert_close(base.tangent_action[0], control.tangent_action[0])
    state["2.bias"].fill_(3.)
    assert net.evaluate(f).checked().energy[1] > base.energy[1]
    state["2.bias"].fill_(float("nan"))
    assert not net.evaluate(f).valid.any()
    state["2.bias"].zero_()
    state["0.weight"].fill_(torch.finfo(f.dtype).max)
    state["0.bias"].fill_(torch.finfo(f.dtype).max)
    assert not net.evaluate(f).valid[1]  # tanh(inf) alone would silently return one.
    for w in state.values():
        w.zero_()
    clean = net.evaluate(f, h).checked()
    torch.testing.assert_close(clean.first_piola, control.first_piola)
    torch.testing.assert_close(clean.tangent_action, control.tangent_action)


def test_mlp_does_not_accept_other_programs_or_mismatched_state(torch, law, mlp):
    nn = torch.nn
    state = mlp.state_dict()

    class Coupled(nn.Sequential):
        def forward(self, x):
            raise AssertionError("The adapter must reject arbitrary forwards")

    for layer in (nn.BatchNorm1d(5), nn.Dropout(), nn.Softmax(dim=0), nn.ReLU()):
        with pytest.raises(TypeError, match="Linear/Tanh"):
            PointwiseMLPEnergy(law, nn.Sequential(mlp[0], layer, mlp[2]), state)
    with pytest.raises(TypeError, match="Sequential"):
        PointwiseMLPEnergy(law, Coupled(*mlp), state)
    for model in (nn.Sequential(nn.Linear(2, 5).double(), mlp[1], mlp[2]),
                  nn.Sequential(mlp[0], mlp[1], nn.Linear(5, 2).double()),
                  nn.Sequential(mlp[0], mlp[1], nn.Linear(5, 1, bias=False).double()),
                  nn.Sequential(mlp[0], mlp[1], nn.Linear(5, 1).float())):
        with pytest.raises(ValueError):
            PointwiseMLPEnergy(law, model, state)
    for bad in (None, "weights.pt", {}, dict(state, extra=1)):
        with pytest.raises(ValueError, match="state_dict"):
            PointwiseMLPEnergy(law, mlp, bad)
    weight = state["0.weight"]
    for invalid in (weight.numpy(), weight.float(), weight[1:], weight.to_sparse(),
                    weight.to("meta"), weight.clone().requires_grad_()*2.):
        with pytest.raises(ValueError):
            PointwiseMLPEnergy(law, mlp, {**state, "0.weight": invalid})
    mlp.register_forward_hook(lambda *args: None)
    with pytest.raises(ValueError, match="hooks"):
        PointwiseMLPEnergy(law, mlp, state)


@pytest.mark.skipif(os.environ.get("AGENTFEM_TEST_CUDA") != "1", reason="Optional CUDA qualification")
def test_cuda_device_energy(torch, law):
    report = qualify("cuda")
    assert report["cuda_verified"] and report["device"] == "cuda"
