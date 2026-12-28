# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay an admitted FP64 Hex8 body batch with supplied Cauchy stresses.

No customer data, FE installation or CUDA libraries are needed for --device cpu.
CUDA additionally requires PyTorch with NVIDIA support and a matching nvcc.
The device owns no history. This does not time a material law or contact.
"""
from __future__ import annotations

import argparse
import ctypes
from contextlib import ExitStack
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NODAL = ("u", "v", "du")
CELLS = dict(g=(8, 3), h=(8, 4), volume=(), hg=(), mass=(8,), rho=(), speed=(),
             length=(), linear=(), quadratic=(), stress=(3, 3), old=(3, 3))
OUTPUT = dict(F=(3, 3), P=(3, 3), force=(8, 3), energy=(), power=(), bound=(),
              work=(), absolute=(), strain=(3, 3), rotation=(3, 3), rejected=())
FIELDS = ("nodes", "starts", "entries", *NODAL, *CELLS, *OUTPUT, "nodal")
LIMIT = np.iinfo(np.int32).max // 8


class Frame(ctypes.Structure):
    """Memory layout of tools/check_hex_batch.cu. All allocations stay owned by Python."""

    _fields_ = [(name, ctypes.c_void_p) for name in FIELDS]


def synthetic(n):
    """Unit cubes with shared faces, non-affine motion and heterogeneous stress."""
    if not 1 <= n <= LIMIT:
        raise ValueError("Invalid Hex8 count")
    rng = np.random.default_rng(518)
    nodes = 4 * np.arange(n, dtype=np.int32)[:, None] + np.arange(8, dtype=np.int32)
    x, y, z = ((2 * ((np.arange(8) >> i) & 1) - 1.) for i in (2, 1, 0))
    g = np.stack((x, y, z), axis=1) / 4
    h = np.stack((x*y, y*z, z*x, x*y*z), axis=1) / 8
    u = rng.normal(0, .01, (4*n+4, 3))
    v = rng.normal(0, .2, u.shape)
    s = rng.normal(size=(n, 3, 3))
    du = v * 1.e-5
    old = np.eye(3) + (u-du)[nodes].swapaxes(1, 2) @ g
    old[96::97, 0, 0] = 1.7  # ordinary, finite points outside the fast polar domain
    return dict(nodes=nodes, old=old, u=u, v=v, du=du, stress=s+s.transpose(0, 2, 1),
                g=np.tile(g, (n, 1, 1)), h=np.tile(h, (n, 1, 1)),
                volume=np.ones(n), hg=np.full(n, .5), mass=np.full((n, 8), .125),
                rho=np.ones(n), speed=np.full(n, 3.), length=np.ones(n),
                linear=np.full(n, .06), quadratic=np.full(n, 1.2))


def prepare(data):
    missing = set(("nodes", *NODAL, *CELLS)).difference(data)
    if missing:
        raise ValueError("Missing input fields: " + ", ".join(sorted(missing)))
    cells, u = data["nodes"], data["u"]
    if (cells.ndim != 2 or cells.shape[1] != 8 or not 1 <= len(cells) <= LIMIT
            or cells.dtype != np.int32 or u.ndim != 2 or not 1 <= len(u) <= LIMIT
            or cells.min() < 0 or cells.max() >= len(u)):
        raise ValueError("Invalid cell connectivity")
    n, nn = len(cells), len(u)
    starts = np.zeros(nn+1, np.int32)
    np.cumsum(np.bincount(cells.ravel(), minlength=nn), out=starts[1:])
    entries = np.argsort(cells.ravel(), kind="stable").astype(np.int32)
    result = dict(nodes=np.require(cells, requirements=("C", "A")), starts=starts, entries=entries)
    for key in (*NODAL, *CELLS):
        shape = (nn, 3) if key in NODAL else (n, *CELLS[key])
        value = data[key]
        if value.shape != shape or value.dtype != np.float64 or not np.isfinite(value).all():
            raise ValueError(f"Invalid FP64 input {key}")
        if key in ("speed", "mass", "length", "volume", "rho") and value.min() <= 0:
            raise ValueError(f"Nonpositive {key}")
        if key in ("hg", "linear", "quadratic") and value.min() < 0:
            raise ValueError(f"Negative {key}")
        result[key] = np.require(value, requirements=("C", "A"))
    return result


def reference(a):
    """Independent NumPy balance, including hourglass and bulk viscosity."""
    nodes, g, h = a["nodes"], a["g"], a["h"]
    u, v, du = (a[k][nodes] for k in NODAL)
    def tr(m):
        return m.swapaxes(1, 2)

    f = np.eye(3) + tr(u) @ g
    j = np.linalg.det(f)
    if np.any(j <= 0):
        raise ValueError("Nonpositive determinant")
    inv = np.linalg.inv(f)
    p = (a["stress"] @ tr(inv)) * j[:, None, None]
    modes = tr(h) @ u
    energy = .5 * a["hg"] * (modes**2).sum((1, 2))
    force = a["volume"][:, None, None]*(g @ tr(p)) + a["hg"][:, None, None]*(h @ modes)
    grad = g @ inv
    rate = (grad * v).sum((1, 2))
    compress = np.minimum(rate, 0.)
    q = a["quadratic"] * a["length"]
    c = a["linear"] * a["speed"] * a["length"]
    stress = a["rho"] * (c * rate - (q * compress)**2)
    current = j * a["volume"]
    damping = (current * stress)[:, None, None] * grad
    bound = (np.sum(grad**2, axis=2) / a["mass"]).sum(axis=1)
    bound *= current * a["rho"] * (c - 2 * q**2 * compress)
    work = du * damping
    force += damping
    nodal = np.zeros_like(a["u"])
    np.add.at(nodal, nodes, force)
    return dict(F=f, P=p, force=force, energy=energy, power=current*stress*rate, bound=bound,
                work=work.sum((1, 2)), absolute=np.abs(work).sum((1, 2)), nodal=nodal)


def check_motion(a, out):
    """Check admitted rows against independent SVD and symmetric eigensolves."""
    mask = out["rejected"]
    if not np.isin(mask, (0., 1.)).all() or not (mask == 0.).any():
        raise ValueError("Invalid or empty motion acceptance")
    for key in ("strain", "rotation"):
        if np.any(out[key][mask == 1.]):
            raise ValueError("Rejected motion was published")
    # Avoid coupling the oracle to the CPU SIMD code or a CUDA toolkit.
    # Bound peak memory independently of mesh size.
    errors = {}
    for rows in np.array_split(np.flatnonzero(mask == 0.), 1 + len(mask)//16384):
        if not len(rows):
            continue
        _, s, vt = np.linalg.svd(a["old"][rows])
        l, t, wt = np.linalg.svd(out["F"][rows])

        def spectral(basis_t, values):
            return (basis_t.swapaxes(1, 2) * values[:, None, :]) @ basis_t

        root = spectral(vt, np.sqrt(s))
        inverse = spectral(vt, 1. / np.sqrt(s))
        delta = inverse @ (spectral(wt, t) - spectral(vt, s)) @ inverse
        eig, q = np.linalg.eigh(.5 * (delta + delta.swapaxes(1, 2)))
        integral = root @ spectral(q.swapaxes(1, 2), np.log1p(eig)) @ inverse
        strain = .5 * (integral + integral.swapaxes(1, 2))
        for key, expected in (("strain", strain), ("rotation", l @ wt)):
            got = out[key][rows]
            # Both are dimensionless. Near identity, cancellation in
            # reconstructed stretches gives an absolute error of O(eps).
            np.testing.assert_allclose(got, expected, rtol=0., atol=128*np.finfo(float).eps,
                                       equal_nan=False, err_msg=key)
            errors[key] = max(errors.get(key, 0.), float(np.max(np.abs(got-expected))))
    return dict(spectral_rows=int(mask.sum()), max_abs=errors)


def compare(result, expected, *, exact=False):
    errors = {}
    for name, ref in expected.items():
        value = result[name]
        if (value.shape != ref.shape or ref.dtype != np.float64
                or not np.isfinite(value).all() or not np.isfinite(ref).all()):
            raise ValueError(f"Invalid result {name}")
        # Keep tolerances local to each physical field, including tiny work.
        scale = float(np.max(np.abs(ref)))
        error = float(np.max(np.abs(value-ref)))
        if exact or name == "rejected":
            np.testing.assert_array_equal(value, ref, err_msg=name)
        else:
            np.testing.assert_allclose(value, ref, rtol=5.e-12, atol=5.e-13*scale, err_msg=name)
        errors[name] = error
    return errors


def build(root, cuda, stack):
    host = os.environ.get("CXX", "cl" if sys.platform == "win32" else "c++")
    compiler = shutil.which("nvcc" if cuda else host)
    if not compiler:
        raise RuntimeError("Missing nvcc" if cuda else "Missing C++ compiler")
    windows = sys.platform == "win32"
    target = root / ("cuda" if cuda else "host")
    target = target.with_suffix(".dll" if windows else ".so")
    if cuda:
        flags = ["-O3", "--std=c++17", "--fmad=false", "-arch=native",
                 "-Xcompiler=/fp:strict" if windows else "-Xcompiler=-fPIC,-ffp-contract=off"]
        # Include the existing inverted and ill-conditioned cell checks.
        smoke = root / ("cell.exe" if windows else "cell")
        subprocess.run([compiler, *flags, str(ROOT/"tools/check_hex_cell.cu"), "-o", str(smoke)],
                       cwd=root, check=True)
        subprocess.run([str(smoke)], cwd=root, check=True, stdout=sys.stderr)
        flags.append("--shared")
    elif windows:
        flags = ["/LD", "/O2", "/std:c++17", "/fp:strict", "/TP"]
    else:
        flags = ["-x", "c++", "-std=c++17", "-O3", "-shared", "-fPIC", "-ffp-contract=off"]
    output = [f"/Fe:{target}"] if windows and not cuda else ["-o", str(target)]
    subprocess.run([compiler, *flags, str(ROOT/"tools/check_hex_batch.cu"), *output],
                   cwd=root, check=True)
    library = ctypes.CDLL(str(target))
    if windows:
        # Windows locks a loaded DLL. Release only after all kernels have
        # joined, before the temporary build directory is removed.
        import _ctypes
        stack.callback(_ctypes.FreeLibrary, library._handle)
    run = library.replay
    run.argtypes = (ctypes.POINTER(Frame), ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    run.restype = ctypes.c_int
    return run


def timed(function, rounds):
    function()
    samples = []
    for _ in range(rounds):
        start = perf_counter()
        function()
        samples.append(1000 * (perf_counter() - start))
    return dict(median_ms=float(np.median(samples)), samples_ms=samples)


def benchmark(root, a, rounds, device):
    with ExitStack() as stack:
        return _benchmark(root, a, rounds, device, stack)


def _benchmark(root, a, rounds, device, stack):
    n, nn = len(a["nodes"]), len(a["u"])
    outputs = {k: np.full((n, *shape), np.nan) for k, shape in OUTPUT.items()}
    outputs["nodal"] = np.full((nn, 3), np.nan)
    host = {**a, **outputs}
    frame = Frame(*(host[k].ctypes.data for k in FIELDS))
    cpu = build(root, False, stack)

    def run_cpu():
        if cpu(ctypes.byref(frame), n, nn, None):
            raise RuntimeError("CPU batch failed")

    report = {"cells": n, "nodes": nn, "device": device, "host_single_thread": timed(run_cpu, rounds)}
    report["numpy_max_abs"] = compare(outputs, reference(a))
    report["motion"] = check_motion(a, outputs)
    report.update(input_bytes=sum(x.nbytes for x in a.values()),
                  output_bytes=sum(x.nbytes for x in outputs.values()))
    if device == "cpu":
        return report, outputs

    import torch
    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError("An NVIDIA GPU and a CUDA-enabled PyTorch build are required")
    gpu = build(root, True, stack)
    report.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                  capability=torch.cuda.get_device_capability(), torch=torch.__version__)
    stream = torch.cuda.current_stream()
    resident = {k: torch.from_numpy(v).to("cuda") for k, v in a.items()}
    copies = {k: torch.from_numpy(np.full_like(v, np.nan)) for k, v in outputs.items()}
    resident.update({k: v.to("cuda") for k, v in copies.items()})
    target = Frame(*(resident[k].data_ptr() for k in FIELDS))

    def run_cuda():
        code = gpu(ctypes.byref(target), n, nn, stream.cuda_stream)
        stream.synchronize()
        if code:
            raise RuntimeError(f"CUDA launch failed ({code})")

    def download():
        for k, tensor in copies.items():
            tensor.copy_(resident[k])
        return {k: v.numpy() for k, v in copies.items()}

    def roundtrip():
        for k, value in a.items():
            resident[k].copy_(torch.from_numpy(value))
        run_cuda()
        download()

    report["cuda_resident"] = timed(run_cuda, rounds)
    report["cuda_max_abs"] = compare(download(), outputs)
    for k in copies:
        resident[k].fill_(float("nan"))
    report["cuda_roundtrip"] = timed(roundtrip, rounds)
    report["cuda_roundtrip_max_abs"] = compare(download(), outputs)
    return report, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    parser.add_argument("--cells", type=int, default=65537)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--frame", type=Path, help="Local admitted frame, with six original reference fields")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    if args.device == "cuda" and not shutil.which("nvcc"):
        parser.error("Missing nvcc. No CPU fallback for CUDA acceptance.")
    refs = {}
    if args.frame:
        with np.load(args.frame, allow_pickle=False) as raw:
            a = prepare(raw)
            refs = {k: raw["ref_" + k] for k in ("F", "P", "force", "energy", "power", "bound")}
    else:
        a = prepare(synthetic(args.cells))
    with tempfile.TemporaryDirectory() as directory:
        report, actual = benchmark(Path(directory), a, args.rounds, args.device)
        if refs:
            report["installed_max_abs"] = compare(actual, refs, exact=True)
    files = ("src/agentfem/_hex_cell.h", "src/agentfem/_history_motion.h",
             "tools/check_hex_cell.cu", "tools/check_hex_batch.cu", "validation/portability/verify_explicit_gpu.py")
    report.update(numpy=np.__version__, host=platform.platform(),
                  source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                 for name in files})
    report.update(scope="Hex8 fast polar path, body and node assembly, prescribed stress",
                  input="local" if refs else "synthetic", passed=True)
    encoded = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
