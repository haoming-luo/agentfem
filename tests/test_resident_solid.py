# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Private 3D device path. The scalar oracle and tensor CPU run without a GPU."""

import ast
import sys

import numpy as np
import pytest

from validation.portability import export_impact_notebook as exporter


@pytest.fixture
def solid():
    pytest.importorskip("dolfinx")
    from validation.portability import verify_resident_solid
    return verify_resident_solid


@pytest.mark.parametrize("device", ["cpu", "torch-cpu"])
def test_moving_impact_and_pointwise_oracle(solid, device):
    if device != "cpu":
        pytest.importorskip("torch")
    report = solid.qualify(3, 1, device)
    assert report["repeatable"] and not report["nvidia_verified"]
    assert report["peak_active"] == 9 and report["peak_force"] > 0.
    assert max(report["scalar_max_abs"].values()) < 1.e-12


@pytest.mark.parametrize("device", ["cpu", "torch-cpu"])
def test_reject_whole_window_then_continue(solid, device):
    if device != "cpu":
        pytest.importorskip("torch")
    data = solid.model(3, tabulated=True)
    data["motion"] = .007
    reference = solid.ResidentSolid(**data, device=device).advance(solid.DT, 33)
    body = solid.ResidentSolid(**data, device=device)
    snapshot = body.advance(solid.DT, 29)
    assert snapshot["peeq"].max() > 0.
    snapshot["u"].fill(np.nan)
    snapshot["plastic"].fill(np.nan)
    with pytest.raises(ValueError, match="Rejected window"):
        body.advance(solid.DT, 65)
    assert body.completed == 29
    trial = body.advance(solid.DT, 4)
    for k in reference:
        np.testing.assert_array_equal(trial[k], reference[k])


@pytest.mark.parametrize("fault", ["capture", "end", "replay", "device_change"])
def test_graph_fault_leaves_last_accepted_window_reusable(solid, monkeypatch, fault):
    """Inject driver faults on real CPU tensors. This is never hardware evidence."""
    from contextlib import contextmanager, nullcontext
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    data = solid.model(3, tabulated=True)
    control = solid.ResidentSolid(**data, device="torch-cpu")
    reference = control.advance(solid.DT, 38)
    body = solid.ResidentSolid(**data, device="torch-cpu")
    assert body.advance(solid.DT, 29)["peeq"].max() > 0.
    accepted = body.snapshot()
    log = []

    def reject():
        log.append(fault)
        raise RuntimeError("Injected graph failure")

    @contextmanager
    def recording(*args, **kwargs):
        if fault == "capture":
            reject()
        yield
        if fault == "end":
            reject()

    stream = SimpleNamespace(wait_stream=lambda _: log.append("wait"),
                             synchronize=lambda: log.append("sync"))
    with monkeypatch.context() as patch:
        # Use real warm-up increments on the private bank before failing.
        patch.setattr(body.storage, "device", "cuda")
        patch.setattr(torch.cuda, "current_device",
                      lambda: 42 if fault == "device_change" else body.storage.target.index)
        patch.setattr(torch.cuda, "Stream", lambda: stream)
        patch.setattr(torch.cuda, "current_stream", lambda: object())
        patch.setattr(torch.cuda, "stream", lambda _: nullcontext())
        patch.setattr(torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay=reject))
        patch.setattr(torch.cuda, "graph", recording)
        with pytest.raises(RuntimeError, match="Active CUDA device changed|Injected graph failure"):
            body.advance(solid.DT, 9, capture=True)
    assert log == ([] if fault == "device_change" else ["wait", fault, "sync"])
    assert body.snapshot()["checksum"] == accepted["checksum"]
    assert body.storage.stats["rejected_windows"] == 1
    assert body.storage.stats["graph_windows"] == 0
    retry = body.advance(solid.DT, 9)
    for name in reference:
        np.testing.assert_array_equal(retry[name], reference[name])


def test_conservative_contact_transfers_force_and_moment(solid):
    data = solid.model(4)
    body = solid.ResidentSolid(**data)
    pos = data["xyz"] + .1 * data["velocity"]
    contact = body.contact
    secondary, primary, gaps, _, ok = contact.evaluate(pos)
    assert ok and (gaps < 0.).all()
    local = np.vstack((secondary, primary))
    np.testing.assert_allclose(local.sum(axis=0), 0., atol=2.e-14)
    moment = np.cross(pos[contact.incidence], local)
    np.testing.assert_allclose(moment.sum(axis=0), 0., atol=2.e-14)


def test_interior_search_tracks_changing_winner_and_rejects_ties(solid):
    from agentfem.boundary_models._resident_contact import MovingFaces
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                    [1., 1., 0.], [.42, .5, .1]])
    model = MovingFaces(np, np.copy, xyz, [4], [[0, 1, 2], [1, 3, 2]], 10., .3)
    xyz[4, 2] = -.02
    for x, winner in ((.42, 0), (.58, 1)):
        xyz[4, 0] = x
        _, primary, gaps, _, ok = model.evaluate(xyz)
        assert ok and gaps[0] < 0.
        assert np.flatnonzero(primary.reshape(2, 3, 3).sum(axis=(1, 2))).tolist() == [winner]
    xyz[4, 0] = .5
    assert not model.evaluate(xyz)[-1]


def test_nodal_sum_retains_empty_rows_and_shared_nodes(solid):
    from agentfem.elements._local_assembly import NodalSum
    for xp in (np, pytest.importorskip("torch")):
        upload = np.copy if xp is np else xp.as_tensor
        add = NodalSum(xp, upload, [3, 1, 3, 1, 3], 5)
        local = np.arange(15, dtype=float).reshape(5, 3)
        np.testing.assert_array_equal(add(upload(local)), [
            [0., 0., 0.], [12., 14., 16.], [0., 0., 0.], [18., 21., 24.], [0., 0., 0.]])
        with pytest.raises(ValueError):
            add(upload(local[:-1]))


def test_reject_invalid_model_and_timestep(solid):
    data = solid.model(2)
    reversed_cells = data["cells"][:, [1, 0, 2, 3]]
    for change in (dict(cells=reversed_cells), dict(query=data["faces"][0]), dict(density=0.),
                   dict(motion=np.inf), dict(penalty=-1.), dict(faces=data["faces"][:, ::-1])):
        with pytest.raises(ValueError):
            solid.ResidentSolid(**(data | change))
    with pytest.raises(TypeError):
        solid.ResidentSolid(**(data | dict(law=object())))
    body = solid.ResidentSolid(**data)
    with pytest.raises(ValueError, match="requires CUDA"):
        body.advance(solid.DT, 1, capture=True)
    for dt in (np.nan, 0., body.dt_limit):
        with pytest.raises(ValueError):
            body.advance(dt, 1)
    assert body.completed == 0


def test_cuda_request_never_silently_falls_back(solid, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError, match="PyTorch"):
        solid.ResidentSolid(**solid.model(2), device="cuda")


@pytest.mark.parametrize("mode,modules,driver", [
    ("solid", exporter.SOLID_MODULES, "verify_resident_solid.py"),
    ("operators", exporter.OPERATOR_MODULES, "verify_gpu_operators.py"),
])
def test_solid_notebook_sources(tmp_path, monkeypatch, mode, modules, driver):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "private.py").write_text("never_bundle = True")
    source = "".join(exporter.notebook(**{mode: True})["cells"][1]["source"])
    assert "never_bundle" not in source and str(tmp_path) not in source
    assignment = next(n for n in ast.parse(source).body
                      if isinstance(n, ast.Assign) and n.targets[0].id == "sources")
    sources = ast.literal_eval(assignment.value)
    assert set(sources) == {*modules, driver}
    for name, text in sources.items():
        root = exporter.HERE if name.startswith("verify_") else exporter.PACKAGE
        assert (root / name).read_text(encoding="utf-8") == text
        compile(text, name, "exec")


def test_cpu_operator_control():
    from validation.portability.verify_gpu_operators import qualify

    run = qualify("cpu", points=257, repeats=1)
    assert run["hex_impact"]["peak_peeq"] > 0.
    assert max(run["hex_impact"]["max_abs"].values()) < 1.e-12
    assert "cuda_sparse" not in run


def test_cuda_replay_with_real_device(solid):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Optional NVIDIA hardware")
    result = solid.qualify(3, 1, "cuda")
    assert result["nvidia_verified"] and result["graph_equals_eager"]
    assert max(result["graph_recovery_max_abs"].values()) < 1.e-12


@pytest.mark.parametrize("shape", [(3, 4, 3), (4, 3, 3), (2, 2, 2), (5, 5, 3)])
def test_small_element_contractions(solid, shape):
    from agentfem.elements._local_assembly import tiny_product

    class DeviceView(np.ndarray):
        is_cuda = True

    x, y, z = shape
    rng = np.random.default_rng(7)
    left = rng.normal(size=(37, y, x)).swapaxes(1, 2)
    right = rng.normal(size=(37, z, y)).swapaxes(1, 2)
    ref = left @ right
    np.testing.assert_allclose(tiny_product(left.view(DeviceView), right), ref, atol=1.e-14)
    with pytest.raises(ValueError):
        tiny_product(left, right[:1])


def test_fixed_boundary_never_stages_a_host_scalar(solid, monkeypatch):
    torch = pytest.importorskip("torch")
    args = solid.model(2)
    args["constrained"] = np.array([0, 1, 2])
    control = solid.ResidentSolid(**args).advance(solid.DT, 8)
    target = solid.ResidentSolid(**args, device="torch-cpu")
    write = torch.Tensor.__setitem__
    seen = []

    def check(tensor, key, value):
        if key is target.indices:
            assert isinstance(value, torch.Tensor) and tensor.device == value.device
            seen.append(value.data_ptr())
        write(tensor, key, value)

    monkeypatch.setattr(torch.Tensor, "__setitem__", check)
    result = target.advance(solid.DT, 8)
    assert len(seen) == 24 and len(set(seen)) == 1
    for name in ("u", "v", "a", "residual"):
        np.testing.assert_allclose(result[name], control[name], atol=2.e-12, rtol=1.e-10)


def test_installed_control_cuda_graph_fixed_and_moving(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Optional NVIDIA hardware")
    from validation.portability.verify_resident_project import qualify

    cases = qualify(tmp_path / "cuda", device="cuda", capture=True)["cases"]
    assert all(item["measurements"]["graph_windows"] > 0 for item in cases.values())


def test_readback_owns_final_storage_for_strided_empty_and_scalar_fields():
    torch = pytest.importorskip("torch")
    from agentfem.time._resident_state import WindowStorage
    store = WindowStorage("torch-cpu")
    field = torch.arange(12, dtype=torch.float64).reshape(3, 4).T
    arrays = store.read_fields(dict(values=field, zero=field[:0], scalar=field[1, 0], flags=field > 3))
    assert all(a.flags.owndata and a.flags.c_contiguous for a in arrays.values())
    assert arrays["zero"].shape == (0, 3) and arrays["scalar"].shape == ()
    field.fill_(-1.)
    np.testing.assert_array_equal(arrays["values"], np.arange(12).reshape(3, 4).T)
    assert arrays["scalar"] == 1. and arrays["flags"].dtype == np.bool_
    assert store.stats["output_bytes"] == sum(a.nbytes for a in arrays.values())
