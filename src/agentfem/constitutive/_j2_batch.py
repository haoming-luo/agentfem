# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""3D isotropic-hardening J2. One array expression for NumPy and optional CUDA."""

from functools import lru_cache
import os
import numpy as np


def execution_device():
    device = os.environ.get("AGENTFEM_J2_DEVICE", "cpu")
    if device not in ("cpu", "cuda"):
        raise ValueError("AGENTFEM_J2_DEVICE must be cpu or cuda.")
    if device == "cuda":
        from mpi4py import MPI
        if MPI.COMM_WORLD.size != 1:
            raise ValueError("CUDA J2 requires one rank.")
    return device


def supports_batch(material):
    from .plasticity import (
        J2LinearIsotropicHardening, J2TabulatedIsotropicHardening, TabulatedIsotropicHardening,
    )
    return (type(material) is J2LinearIsotropicHardening
            or (type(material) is J2TabulatedIsotropicHardening
                and type(material.isotropic_hardening) is TabulatedIsotropicHardening))


# Minor symmetry only. 11,22,33,23,13,12 are tensor entries, without
# engineering shear factors. Restore the full tensor for the existing FE API.
_PAIRS = np.array([0, 4, 8, 5, 2, 1])
_COMPONENT = np.array([0, 5, 4, 5, 1, 3, 4, 3, 2])
_EXPAND = (6 * _COMPONENT[:, None] + _COMPONENT).ravel()


@lru_cache(maxsize=2)
def _basis(compact=False):
    eye = np.eye(3)
    volume = np.einsum("ij,kl->ijkl", eye, eye)
    symmetric = 0.5 * (np.einsum("ik,jl->ijkl", eye, eye) + np.einsum("il,jk->ijkl", eye, eye))
    dev = symmetric - volume / 3.0
    if compact:
        pairs = np.ix_(_PAIRS, _PAIRS)
        return eye, volume.reshape(9, 9)[pairs], dev.reshape(9, 9)[pairs], _PAIRS
    return eye, volume, dev


def _coordinates(curve, shear):
    points, values, slopes = curve._segments()
    thresholds = 3 * shear * points + values
    # Match the scalar law's right derivative within eight ulps of a knot.
    right = np.append(points[1:] - 8 * np.spacing(points[1:]), np.inf)
    return points, values, slopes, thresholds, right


_cached_coordinates = lru_cache(maxsize=8, typed=True)(_coordinates)


def _table(material):
    """Reuse only small immutable built-in tables, never trial data."""
    from .plasticity import TabulatedIsotropicHardening

    curve = material.isotropic_hardening
    if type(curve) is TabulatedIsotropicHardening and len(curve.yield_stress) <= 1024:
        return _cached_coordinates(curve, material.shear_modulus)
    return _coordinates(curve, material.shear_modulus)


def _tabulated_strength(xp, points, values, slopes, p):
    index = xp.searchsorted(points[1:], p, side="right")
    return index, values[index] + slopes[index] * (p - points[index])


def _tabulated_return(xp, table, q, p, stiffness):
    points, values, slopes, thresholds, right = table
    old, strength = _tabulated_strength(xp, points, values, slopes, p)
    active = q - strength > 1.e-12 * xp.where(strength > 1., strength, 1.)
    # q + 3G p_old = Y(p_new) + 3G p_new. Locate the terminal interval
    # directly, even when one increment crosses many knots. Subtract locally
    # to retain small increments on top of a large accumulated strain.
    end = xp.searchsorted(thresholds[1:], q + stiffness * p, side="right")
    end = xp.maximum(old, end)
    offset = xp.where(end == old, 0., points[end] - p)
    left = xp.where(end == old, strength, values[end])
    dp = xp.where(active, offset + (q - stiffness * offset - left) / (stiffness + slopes[end]), 0.)
    updated = p + dp
    index = xp.searchsorted(points[1:], updated, side="left")
    at_knot = (index < len(points) - 1) & (updated >= right[index])
    tangent = slopes[xp.where(at_knot, index + 1, index)]
    return active, dp, tangent


def expand_tangent(z, bulk):
    """Expand the symmetric J2 action for callers requesting DDSDDE."""
    _, volume, dev = _basis()
    n = z[:, _COMPONENT]
    matrix = z[:, 6, None, None] * dev.reshape(9, 9)
    matrix += float(bulk) * volume.reshape(9, 9)
    matrix -= (z[:, 7, None] * n)[:, :, None] * n[:, None, :]
    return matrix.reshape(-1, 3, 3, 3, 3)


def _radial_return(xp, basis, material, strain, pe, peeq, *, table=None, tangent_out=None,
                   factored=False, stress_only=False):
    """Same stress measure, tensor shear and yield tolerance as the scalar oracle."""
    if stress_only and (tangent_out is not None or factored):
        raise ValueError("Stress-only return cannot also request a tangent.")
    eye, volume, dev = basis[:3]
    g, k = material.shear_modulus, material.bulk_modulus
    elastic = strain - pe
    trace = (elastic[:, 0, 0] + elastic[:, 1, 1] + elastic[:, 2, 2])[:, None, None]
    trial = 2 * g * (elastic - (trace / 3) * eye) + (k * trace) * eye
    pressure = (trial[:, 0, 0] + trial[:, 1, 1] + trial[:, 2, 2])[:, None, None] / 3
    s = trial - pressure * eye
    q = xp.sqrt(1.5 * (s * s).sum(axis=(1, 2)))
    if table is None:
        h = material.hardening_modulus
        strength = material.yield_stress + h * peeq
        excess = q - strength
        active = excess > 1.e-12 * xp.where(strength > 1., strength, 1.)
        dp = xp.where(active, excess / (3 * g + h), 0.)
    else:
        active, dp, h = _tabulated_return(xp, table, q, peeq, 3 * g)
    # Mask before division, including purely hydrostatic loading.
    inv_q = 1. / xp.where(active, q, 1.)
    flow = (1.5 * s) * inv_q[:, None, None]
    reduction = 1. - 3 * g * dp * inv_q
    stress = xp.where(active[:, None, None], pressure * eye + reduction[:, None, None] * s, trial)
    updated_pe, updated_p = pe + dp[:, None, None] * flow, peeq + dp
    if stress_only:
        # Explicit integration needs the history but no Newton linearization.
        return stress, None, updated_pe, updated_p, dp
    slope = 1. / (3 * g + h) - dp * inv_q
    if factored:
        # n = s_trial/q_trial in tensor order 11,22,33,23,13,12.
        # C = K I (x) I + a P_dev - b n (x) n. Only K is a mesh constant.
        direction = s.reshape(-1, 9)[:, basis[3]]
        tangent_out[:, :6] = direction * xp.where(active, inv_q, 0.)[:, None]
        tangent_out[:, 6] = 2 * g * reduction
        tangent_out[:, 7] = xp.where(active, 9 * g**2 * slope, 0.)
        return stress, tangent_out, updated_pe, updated_p, dp
    radial = xp.where(active, inv_q * slope, 0.)
    left = (6 * g**2 * radial)[:, None, None] * s
    a, b = left.reshape(-1, 9), flow.reshape(-1, 9)
    if len(basis) == 4:
        a, b = a[:, basis[3]], b[:, basis[3]]
    width = a.shape[1]
    tangent = xp.multiply((2 * g * reduction)[:, None, None],
                          dev.reshape(width, width), out=tangent_out)
    tangent += k * volume.reshape(width, width)
    tangent -= a[:, :, None] * b[:, None, :]
    if width == 9:
        tangent = tangent.reshape(-1, 3, 3, 3, 3)
    return stress, tangent, updated_pe, updated_p, dp


def _symmetric(a, *, exact=False):
    # The full transpose is less work on small batches. On larger batches
    # read each off-diagonal pair once and bound the temporary to one column.
    if len(a) < 512:
        if exact:
            return np.array_equal(a, a.swapaxes(1, 2))
        return not np.any(np.abs(a - a.swapaxes(1, 2)) > 1.e-12)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        left, right = a[:, i, j], a[:, j, i]
        if not np.array_equal(left, right) and (exact or np.max(np.abs(left - right)) > 1.e-12):
            return False
    return True


def _deviatoric(a):
    return not np.any(np.abs(a[:, 0, 0] + a[:, 1, 1] + a[:, 2, 2]) > 1.e-10)


def _validate(strain, pe, peeq, *, factored=False):
    n = len(strain)
    if strain.shape != (n, 3, 3) or pe.shape != strain.shape or peeq.shape != (n,):
        raise ValueError("Expected (n,3,3) strain and plastic strain, and (n,) equivalent strain.")
    if any(field.dtype != np.float64 for field in (strain, pe, peeq)):
        raise ValueError("J2 requires finite float64 inputs.")
    # Keep symmetry, trace and finite checks on the same cache-resident rows.
    for start in range(0, n, 16384):
        part = slice(start, start + 16384)
        x, e, p = strain[part], pe[part], peeq[part]
        if not (np.isfinite(x).all() and np.isfinite(e).all() and np.isfinite(p).all()):
            raise ValueError("J2 requires finite float64 inputs.")
        if not (_symmetric(x, exact=factored) and _symmetric(e, exact=factored)):
            if factored:
                raise ValueError("Factored J2 requires symmetric tensor entries.")
            raise ValueError("J2 requires symmetric strains.")
        if np.any(p < 0.) or not _deviatoric(e):
            raise ValueError("J2 requires deviatoric plastic strain and nonnegative equivalent strain.")


def _hardening_data(material):
    from .plasticity import J2TabulatedIsotropicHardening
    return _table(material) if type(material) is J2TabulatedIsotropicHardening else None


def _device_constants(material):
    return (*_basis(True), *(_hardening_data(material) or ()))


def _factored_tile(torch, constants, material, strain, previous, output):
    stress, _, pe, p, dp = _radial_return(
        torch, constants[:4], material, strain, *previous, table=constants[4:] or None,
        factored=True, tangent_out=output[:, 9:17])
    for field in (stress, pe, p, dp):
        if field.device != output.device or field.dtype != torch.float64:
            raise RuntimeError("Invalid J2 device or tensor type.")
    output[:, :9] = stress.reshape(-1, 9)
    output[:, 17:26] = pe.reshape(-1, 9)
    output[:, 26] = p
    output[:, 27] = dp


def _check_response(stress, plastic):
    if not (_symmetric(stress) and _symmetric(plastic)):
        raise ValueError("J2 update lost tensor symmetry.")
    if not _deviatoric(plastic):
        raise ValueError("J2 update lost plastic incompressibility.")


def _unpack(packed):
    return (packed[:, :9].reshape(-1, 3, 3), packed[:, 9:17],
            packed[:, 17:26].reshape(-1, 3, 3), packed[:, 26], packed[:, 27])


def _check_packet(packed):
    stress, _, plastic, _, _ = _unpack(packed)
    _check_response(stress, plastic)


def _trial_fields(packet):
    return _unpack(packet)[2:4]


def _factored_batch(workspace, torch, device, material, strain, pe, peeq):
    packed = workspace.evaluate(torch, device, material, _device_constants, _factored_tile,
                                strain, (pe, peeq), 28, check=_check_packet, trial_fields=_trial_fields)
    return _unpack(packed)


def _cuda():
    from ..dependencies import cuda_torch
    return cuda_torch("J2")


def integrate(material, strain, pe, peeq, *, device, factored=False, workspace=None):
    """Keep every tile private until all numerical checks pass."""
    _validate(strain, pe, peeq, factored=factored)
    if device not in ("cpu", "cuda"):
        raise ValueError("J2 integration requires cpu or cuda with real float64.")
    torch = _cuda() if device == "cuda" else None
    if factored and torch is not None:
        from ._device_batch import DeviceBatch
        target = torch.device("cuda", torch.cuda.current_device())
        # A one-shot call cannot reuse a host mirror after returning.
        if workspace is None:
            workspace = DeviceBatch(history_bytes=0)
        return _factored_batch(workspace, torch, target, material, strain, pe, peeq)
    outputs = _integrate_tiles(material, strain, pe, peeq, torch, factored)
    _check_response(outputs[0], outputs[2])
    return outputs


def _copy_dense_tile(torch, result, outputs, compact):
    """Transfer the tangent and one block of all remaining point fields."""
    if any(field.dtype != torch.float64 for field in result):
        raise FloatingPointError("Invalid J2 batch result.")
    stress, tangent, pe, p, dp = result
    values = tangent.cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError("Invalid J2 batch result.")
    if compact:
        # Keep the 36-to-81 expansion temporary small even for a full tile.
        source, dest = values.reshape(-1, 36), outputs[1].reshape(-1, 81)
        for start in range(0, len(source), 256):
            part = slice(start, start + 256)
            dest[part] = source[part, _EXPAND]
        del source
    else:
        outputs[1][:] = values
    del values
    # Concatenating only 20 doubles per point keeps the extra device block
    # smaller than the rank-one tangent temporary already used by the return.
    packed = torch.cat((stress.reshape(-1, 9), pe.reshape(-1, 9),
                        p[:, None], dp[:, None]), dim=1).cpu().numpy()
    if not np.isfinite(packed).all():
        raise FloatingPointError("Invalid J2 batch result.")
    outputs[0][:] = packed[:, :9].reshape(-1, 3, 3)
    outputs[2][:] = packed[:, 9:18].reshape(-1, 3, 3)
    outputs[3][:], outputs[4][:] = packed[:, 18], packed[:, 19]


def _integrate_tiles(material, strain, pe, peeq, torch, factored):
    table = _hardening_data(material)
    # Public, dense updates also support strains symmetric only to tolerance.
    compact = factored or (torch is not None and all(_symmetric(a, exact=True) for a in (strain, pe)))
    basis = _basis(compact)
    if torch is not None:
        from ._device_batch import _contiguous
        device = "cuda"
        basis = tuple(torch.as_tensor(a, device=device) for a in basis)
        if table is not None:
            table = tuple(torch.as_tensor(a, device=device) for a in table)
    n = len(strain)
    outputs = (np.empty_like(strain), np.empty((n, 8) if factored else (n, 3, 3, 3, 3)), np.empty_like(pe),
               np.empty_like(peeq), np.empty_like(peeq))
    tile = 32768 if torch is not None else 2048
    for start in range(0, n, tile):
        part = slice(start, start + tile)
        inputs = (strain[part], pe[part], peeq[part])
        if torch is not None:
            tensors = (torch.as_tensor(_contiguous(a), device=device) for a in inputs)
            result = _radial_return(torch, basis, material, *tensors, table=table)
            if not all(a.device.type == "cuda" for a in result):
                raise RuntimeError("CUDA J2 returned a non-CUDA tensor.")
            _copy_dense_tile(torch, result, tuple(target[part] for target in outputs), compact)
            del result
            continue
        target = outputs[1][part]
        values = _radial_return(np, basis, material, *inputs, table=table,
                                factored=factored, tangent_out=target if factored
                                else target.reshape(-1, 9, 9))
        for target, value in zip(outputs, values, strict=True):
            if value.dtype != np.float64 or not np.isfinite(value).all():
                raise FloatingPointError("Invalid J2 batch result.")
            if target is outputs[1]:
                continue  # Written directly into the unpublished trial buffer.
            target[part] = value
    return outputs
