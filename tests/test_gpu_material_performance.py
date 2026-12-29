# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Execution and ownership controls for the FP64 material batch."""
import json
import sys

import numpy as np
import pytest

from agentfem.constitutive import _j2_batch as batch, plasticity as c
from agentfem.constitutive._device_batch import DeviceBatch
from validation.portability import verify_material_throughput as verify


def _law():
    curve = c.TabulatedIsotropicHardening((0., .001, .004), (200., 205., 215.))
    return c.J2TabulatedIsotropicHardening(200000., .3, curve)


@pytest.mark.parametrize("n", [1, 511, 512, 2051])
def test_strided_symmetry_and_exact_or_tolerant_inputs(n):
    law = _law()
    x, pe, p = (field[::-1] for field in verify._inputs(law, n)[0])
    dense = batch.integrate(law, x, pe, p, device="cpu")
    compact = batch.integrate(law, x, pe, p, device="cpu", factored=True)
    verify._verify(law, (x, pe, p), compact, dense)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        changed = x.copy()
        changed[-1, i, j] += 1.e-18
        with pytest.raises(ValueError, match="symmetric"):
            batch.integrate(law, changed, pe, p, device="cpu", factored=True)
        assert batch.integrate(law, changed, pe, p, device="cpu")[1].shape == dense[1].shape
        changed[-1, i, j] += 1.e-6
        with pytest.raises(ValueError, match="symmetric"):
            batch.integrate(law, changed, pe, p, device="cpu")


def test_late_factored_input_cannot_escape_validation():
    n = 32769
    strain = np.zeros((n, 3, 3))
    plastic = strain.copy()
    history = np.zeros(n)
    for field, index, value, message in (
        (history, -1, -1., "nonnegative"),
        (plastic, (16384, 0, 0), 1.e-9, "deviatoric"),
        (strain, (-1, 2, 1), 1.e-18, "symmetric"),
        (plastic, (-1, 2, 2), np.inf, "finite"),
    ):
        field[index] = value
        with pytest.raises(ValueError, match=message):
            batch.integrate(_law(), strain, plastic, history, device="cpu", factored=True)
        field[index] = 0.


@pytest.mark.parametrize("column,value,error,message", [
    (1, 1.e-8, ValueError, "symmetry"),
    (17, 1.e-8, ValueError, "incompressibility"),
    (10, float("nan"), FloatingPointError, "Invalid material"),
])
def test_incomplete_final_packet_rejected_before_publication(monkeypatch, column, value, error, message):
    torch = pytest.importorskip("torch")
    law = _law()
    x = np.zeros((8193, 3, 3))
    work = DeviceBatch(tile=len(x))

    def trial():
        return batch._factored_batch(work, torch, torch.device("cpu"), law, x, x, np.zeros(len(x)))

    original = batch._factored_tile
    expected = trial()

    def corrupt(*args):
        original(*args)
        args[-1][-1, column] = value

    with monkeypatch.context() as patch:
        patch.setattr(batch, "_factored_tile", corrupt)
        with pytest.raises(error, match=message):
            trial()
    for actual, saved in zip(trial(), expected, strict=True):
        np.testing.assert_array_equal(actual, saved)


def test_prepared_material_table_tracks_shear_and_extrapolation():
    from dataclasses import replace
    law = _law()
    batch._cached_coordinates.cache_clear()
    first = batch._table(law)
    batch._table(_law())
    assert batch._cached_coordinates.cache_info().hits == 1
    second = batch._table(replace(law, young=law.young / 2))
    assert not np.array_equal(first[3], second[3])
    extended = replace(law.isotropic_hardening, extrapolation="linear")
    third = batch._table(replace(law, isotropic_hardening=extended))
    assert first[2][-1] == 0. and third[2][-1] > 0.


def test_independent_field_uploads_reverts_and_signed_zero():
    torch = pytest.importorskip("torch")
    law = _law()
    x, pe, p = verify._inputs(law, 64)[0]
    work = DeviceBatch(tile=64)

    def trial():
        result = batch._factored_batch(work, torch, torch.device("cpu"), law, x, pe, p)
        cpu = batch.integrate(law, x, pe, p, device="cpu", factored=True)
        for actual, expected in zip(result, cpu, strict=True):
            np.testing.assert_allclose(actual, expected, rtol=1.e-11, atol=1.e-11)
        return work.stats["input_bytes"]

    first = x.nbytes + pe.nbytes + p.nbytes
    assert trial() == trial() == first
    p[3] += .0001
    assert trial() == first + p.nbytes
    pe[5, 0, 2] = pe[5, 2, 0] = .01
    assert trial() == first + p.nbytes + pe.nbytes
    x[0, 0, 0] = -0.
    assert trial() == first * 2
    assert torch.signbit(work.x[0, 0, 0])
    assert work.stats["history_field_uploads"] == 4
    assert work.stats["strain_hits"] == 3 and work.stats["strain_uploads"] == 2
    work.history_bytes = 0
    assert trial() == first * 3
    assert work.stats["allocations"] == 2 and not work.resident
    assert work._input is None and work._accepted is None


def test_failed_strain_upload_forces_clean_restore(monkeypatch):
    torch = pytest.importorskip("torch")
    law = _law()
    x, pe, p = verify._inputs(law, 32)[0]
    work = DeviceBatch(tile=32)

    def trial():
        return batch._factored_batch(work, torch, torch.device("cpu"), law, x, pe, p)

    expected = trial()
    original = x.copy()
    x *= -.8
    copy = torch.Tensor.copy_

    def interrupted(dest, source):
        copy(dest, source)
        raise RuntimeError("interrupted strain copy")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "copy_", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            trial()
    assert work._input is None
    x[:] = original
    for actual, ref in zip(trial(), expected, strict=True):
        np.testing.assert_array_equal(actual, ref)
    assert not work.stats["strain_hits"]


def test_reversed_singleton_tail_is_streamed_without_stale_values():
    torch = pytest.importorskip("torch")
    law = _law()
    inputs = tuple(field[::-1] for field in verify._inputs(law, 17)[0])
    workspace = DeviceBatch(tile=8, history_bytes=0)
    result = batch._factored_batch(workspace, torch, torch.device("cpu"), law, *inputs)
    verify._verify(law, inputs, result, batch.integrate(law, *inputs, device="cpu"))
    assert workspace.stats["strain_uploads"] == workspace.stats["history_uploads"] == 3
    assert workspace.stats["input_bytes"] == sum(field.nbytes for field in inputs)


@pytest.mark.parametrize("compact", [False, True])
def test_dense_tile_two_host_reads_and_invalid_values(monkeypatch, compact):
    torch = pytest.importorskip("torch")
    law = _law()
    x, pe, p = verify._inputs(law, 513)[0]
    if not compact:
        x[-1, 0, 1] += 1.e-18
    fields = tuple(map(torch.from_numpy, (x, pe, p)))
    basis = tuple(map(torch.from_numpy, batch._basis(compact)))
    table = tuple(map(torch.from_numpy, batch._table(law)))
    values = batch._radial_return(torch, basis, law, *fields, table=table)
    dense = batch.integrate(law, x, pe, p, device="cpu")
    outputs = tuple(np.empty_like(a) for a in dense)
    calls = []
    cpu = torch.Tensor.cpu

    def observe(tensor):
        calls.append(tensor.shape)
        return cpu(tensor)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", observe)
        batch._copy_dense_tile(torch, values, outputs, compact)
    assert calls == [values[1].shape, (len(x), 20)]
    verify._verify(law, (x, pe, p), outputs, dense)
    for index in (1, 4):
        broken = list(values)
        broken[index] = torch.full_like(broken[index], torch.nan)
        with pytest.raises(FloatingPointError, match="Invalid J2"):
            batch._copy_dense_tile(torch, broken, outputs, compact)


def test_cpu_throughput_report_and_missing_accelerator(monkeypatch):
    report = verify.run("cpu", [19, 513], 1)
    json.dumps(report, allow_nan=False)
    assert len(report["cases"]) == 4
    for case in report["cases"]:
        assert not any(k.startswith("cuda") for k in case)
        assert case["cpu_resident_kernel"]["median_ms"] > 0.
        for mode in ("cpu_dense", "cpu_factored"):
            hist = case[mode]
            assert hist["median_ms"] == hist["samples_ms"][0] > 0.
            assert hist["peak_traced_host_bytes"] > 0
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError, match="PyTorch"):
        verify.run("cuda", [19], 1)


def test_resident_arithmetic_alternates_strain_without_committing_history():
    torch = pytest.importorskip("torch")
    law = _law()
    inputs = verify._inputs(law, 257)
    accepted = tuple(field.copy() for field in inputs[0][1:])
    update = verify._resident(torch, torch.device("cpu"), law, inputs)
    for index in (0, 1, 0):
        tensors = tuple(field.numpy() for field in update(index))
        reference = batch.integrate(law, *inputs[index], device="cpu")
        verify._verify(law, inputs[index], tensors, reference)
        for actual, previous in zip(inputs[index][1:], accepted, strict=True):
            np.testing.assert_array_equal(actual, previous)
