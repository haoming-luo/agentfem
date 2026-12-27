# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared synthetic controls. No FE frontend or DOLFINx runtime required."""

from math import ceil
from statistics import median
from time import perf_counter

import numpy as np

from agentfem.backends import _cudss
from agentfem.constitutive import _j2_batch, plasticity as constitutive


def compare(tasks, repeats, verify):
    """Warm each task, then alternate order. Every task returns host answers."""
    control = None
    first = {}
    times = {name: [] for name in tasks}
    for i in range(repeats + 1):
        for name in (tasks if i % 2 == 0 else reversed(tasks)):
            start = perf_counter()
            values = tasks[name]()
            ms = (perf_counter() - start) * 1000
            if control is None:
                control = values
            verify(values, control)
            if i:
                times[name].append(ms)
            else:
                first[name] = ms
    return {key: dict(first_ms=first[key], samples_ms=t, median_ms=median(t),
                      speedup_vs_cpu=median(times["cpu"]) / median(t)) for key, t in times.items()}


def _check_sparse(stats, expected):
    if expected:
        assert stats["plans"] == stats["frees"] > 0
        assert stats["plans"] + stats["reuses"] == stats["factorizations"]
        assert stats["factorizations"] + stats["numeric_reuses"] <= stats["solves"]
        assert stats["result_bytes"] == stats["rhs_bytes"] > 0 and stats["csr_bytes"] > 0
        assert 0. <= stats["max_backward_error"] <= 1.e-9
    else:
        assert stats["plans"] == stats["solves"] == 0


def check_lu(package):
    """The same changing, nonsymmetric sparse systems on CPU and cuDSS."""
    from scipy.sparse import csr_array
    from agentfem.backends._serial_factor import factorize, close_factor
    from agentfem.backends._local_lu import solve_columns

    explicit = csr_array([[2., 2.], [3., 5.]])
    loads = np.arange(6.).reshape(2, 3)[:, ::-1]
    defects = []

    def check(a, b, x):
        np.testing.assert_allclose(x, np.linalg.solve(a.toarray(), b), atol=1.e-13, rtol=1.e-12)
        defects.append(float(np.max(np.abs(a @ x - b))))
        assert defects[-1] <= 1.e-12

    cuda = package == _cudss.PACKAGE
    with _cudss.measure() as stats:
        check(explicit, loads, solve_columns(explicit.tocsc(), loads, package))
        factor = factorize(explicit, package)
        try:
            for b in (np.eye(2), np.ones(2)):
                check(explicit, b, factor.solve(b))
            # New values, new graph, then new graph at unchanged nnz.
            for matrix in (explicit * 2., csr_array([[2., 0.], [3., 5.]]),
                           csr_array([[2., 3.], [0., 5.]])):
                if cuda:
                    factor.refactor(matrix)
                else:
                    close_factor(factor)
                    factor = factorize(matrix, package)
                check(matrix, loads, factor.solve(loads))
        finally:
            close_factor(factor)
    _check_sparse(stats, cuda)
    if cuda:
        assert stats["plans"] == 4 and stats["reuses"] == 1
        assert stats["load_columns"] == 15
    return dict(max_abs_residual=max(defects), systems_checked=len(defects),
                **({"cudss": stats} if cuda else {}))


def sparse_corrections(device, repeats, *, repeated=False):
    """Separate changing tangents from six RHS per fixed tangent."""
    from scipy.sparse import diags
    from agentfem.backends._serial_factor import factorize

    n = 1024
    stencil = diags([-.5, -1., 6., -.7, -.4], [-32, -1, 0, 1, 32], (n, n), format="csr")
    free = np.arange(n) % 17 != 0
    exact = np.sin(np.arange(n) / 11.) * free
    rows = np.repeat(np.arange(n), np.diff(stencil.indptr))
    diagonal = rows == stencil.indices
    systems = []
    for step in range(24):
        i = step // 6 if repeated else step
        a = stencil.copy()
        a.data[diagonal] += .125 * i
        a.data[~diagonal & ((rows + i) % 3 == 0)] = 0.
        scale = (-1.)**step * (1 + step / 32) if repeated else 1.
        systems.append((a, a @ (scale * exact)))
    counters = {}

    def solve(mode):
        cuda = mode != "cpu"
        with _cudss.measure() as stats:
            plan = _cudss.CudaFactor() if cuda else None
            try:
                solutions = []
                for matrix, rhs in systems:
                    if cuda:
                        plan.refactor(matrix, free=free, reuse_numeric=mode == "cuda")
                        solutions.append(plan.solve(rhs[free]))
                        if mode == "cuda_fresh":
                            plan.close()
                    else:
                        solutions.append(factorize(matrix[free][:, free]).solve(rhs[free]))
            finally:
                if plan is not None:
                    plan.close()
        _check_sparse(stats, cuda)
        if cuda:
            expected = len(systems) if mode == "cuda_fresh" else 1
            hits = 20 if repeated and mode == "cuda" else 0
            assert stats["reduction_builds"] == stats["plans"] == expected
            assert stats["numeric_reuses"] == hits
            assert stats["reduction_reuses"] == stats["reuses"] + hits == len(systems) - expected
            assert stats["factorizations"] + hits == stats["solves"] == len(systems)
            counters[mode] = stats
        return np.stack(solutions)

    errors = []
    reference = exact[free]
    if repeated:
        steps = np.arange(len(systems))
        reference = ((-1.)**steps * (1 + steps / 32))[:, None] * reference

    def verify(actual, cpu):
        errors.append(float(np.max(np.abs(actual - reference))))
        assert errors[-1] <= 1.e-12
        np.testing.assert_allclose(actual, cpu, atol=1.e-12, rtol=0.)

    baseline = "cuda_symbolic" if repeated else "cuda_fresh"
    modes = ("cpu", baseline, "cuda") if device == "cuda" else ("cpu",)
    timing = compare({name: lambda name=name: solve(name) for name in modes}, repeats, verify)
    if device == "cuda":
        metric = "speedup_vs_symbolic" if repeated else "speedup_vs_fresh"
        timing["cuda"][metric] = timing[baseline]["median_ms"] / timing["cuda"]["median_ms"]
    return dict(dofs=n, free_dofs=int(free.sum()), corrections=len(systems),
                rhs_per_tangent=6 if repeated else 1,
                max_abs_error=max(errors), timing=timing, counters=counters,
                scope="Host CSR reduction through release, including operand resets and residual checks. "
                      "Fixed stencil with stored zeros. CPU refactors each system. Counters cover "
                      "the last run. No FEM assembly or material update.")


def material(n, device, repeats, *, tabulated=False, factored=False):
    from agentfem.constitutive._device_batch import DeviceBatch
    workspace = DeviceBatch() if factored and device == "cuda" else None
    if tabulated:
        curve = constitutive.TabulatedIsotropicHardening(
            (0., .0001, .0005, .001, .002, .003, .006), (200., 204., 209., 216., 220., 222., 232.))
        law = constitutive.J2TabulatedIsotropicHardening(200000., .3, curve)
    else:
        law = constitutive.J2LinearIsotropicHardening(200000., .3, 200., 2000.)
    x = np.random.default_rng(17).standard_normal((n, 3, 3))
    e = .002 * (x + x.swapaxes(1, 2))
    e[::7] = 0.
    pe, p = _j2_batch.integrate(law, -.6 * e, np.zeros_like(e), np.zeros(n), device="cpu")[2:4]
    inputs = (e, pe, p)

    def run(target):
        if target == "mps":
            # No MPS float64. Never pass FP32 to the equilibrium or state layer.
            import torch
            def send(a):
                return torch.as_tensor(a, dtype=torch.float32, device="mps")
            y = _j2_batch._radial_return(torch, tuple(map(send, _j2_batch._basis())),
                                         law, *map(send, inputs))
            if any(a.device.type != "mps" for a in y):
                raise AssertionError("Expected MPS tensors.")
            return tuple(a.cpu().numpy() for a in y)
        return _j2_batch.integrate(law, *inputs, device=target,
                                  factored=factored, workspace=workspace)

    # Same-expression parity cannot detect an error shared by both devices.
    # Sample the independent point law once, outside every timed interval.
    rows = np.unique(np.linspace(0, n - 1, 17, dtype=int))
    reference_points = [law.update(e[i], constitutive.J2PlasticState(pe[i], p[i])) for i in rows]
    scalar = (np.stack([r.stress for r in reference_points]),
              np.stack([r.algorithmic_tangent for r in reference_points]),
              np.stack([r.state.plastic_strain for r in reference_points]),
              np.array([r.state.equivalent_plastic_strain for r in reference_points]),
              np.array([r.plastic_multiplier_increment for r in reference_points]))
    errors = {}
    def verify(values, cpu):
        # Compare all tensor components against the scalar law, outside timing.
        if factored:
            def dense(out):
                return (out[0], _j2_batch.expand_tangent(out[1], law.bulk_modulus), *out[2:])
            values, cpu = dense(values), dense(cpu)
        for name, value, baseline, point in zip(("S", "C", "PE", "PEEQ", "dp"),
                                                 values, cpu, scalar, strict=True):
            delta = float(np.max(np.abs(value - baseline)))
            errors[name] = max(errors.get(name, 0.), delta)
            if value.dtype == np.float32 and device == "mps":
                # Exploratory scale-relative error only.
                if not delta <= 1.e-5 * float(np.max(np.abs(baseline))):
                    raise AssertionError((name, delta))
            else:
                assert value.dtype == np.float64
                atol = 1.e-9 if name == "C" else 1.e-12
                np.testing.assert_allclose(value, baseline, rtol=1.e-10, atol=atol)
                np.testing.assert_allclose(value[rows], point, rtol=1.e-10, atol=atol)
    tasks = {"cpu": lambda: run("cpu")}
    if device != "cpu":
        tasks[device] = lambda: run(device)
    if workspace is not None:
        import torch
        torch.cuda.reset_peak_memory_stats()
    timings = compare(tasks, repeats, verify)
    evidence = {}
    if workspace is not None:
        assert workspace.stats["allocations"] == 1
        assert workspace.stats["downloads"] == (repeats + 1) * ceil(n / workspace.tile)
        assert workspace.stats["output_bytes"] == (repeats + 1) * n * 28 * 8
        assert workspace.stats["history_hits"] == (repeats if workspace.resident else 0)
        evidence = dict(transfers=workspace.stats, torch_peak_bytes=torch.cuda.max_memory_allocated())
    if device == "mps":
        # Incomparable precision. Keep raw measurements, never publish a speedup.
        timings["mps"].pop("speedup_vs_cpu")
    return dict(**evidence, points=n, scalar_reference_points=len(rows), timing=timings, max_abs=errors,
                precision={d: "float32" if d == "mps" else "float64" for d in tasks})


def _hex_impact(device):
    """Two bulk laws and two independent weighted Q1 pairs in one restart."""
    from agentfem.mechanics._resident_solid import ResidentSolid
    from agentfem.constitutive.viscoelasticity import IsotropicGeneralizedMaxwell

    base = np.indices((2, 2, 2)).reshape(3, -1)[::-1].T.astype(float)
    xyz = np.vstack((base, base * (.5, .5, 1.) + (.25, .25, 1.002)))
    velocity = np.zeros_like(xyz)
    velocity[8:12, 2] = -.1
    constrained = np.arange(48).reshape(-1, 3)[np.r_[0:4, 12:16]].ravel()
    parts = ((constitutive.J2LinearIsotropicHardening(100., .25, .08, 2.), np.arange(8)),
             (IsotropicGeneralizedMaxwell(40., 12., [4.], [2.], [.012]), np.arange(8, 16)))
    args = dict(xyz=xyz, cells=np.arange(16).reshape(2, 8), velocity=velocity, density=2.,
                law=parts, constrained=constrained, interactions=[
                    dict(query=np.arange(8, 12), faces=np.array([[4, 5, 7, 6]]),
                         motion=.03, penalty=penalty/16.) for penalty in (110., 190.)])
    motion = np.zeros((24, len(constrained), 3))
    # Prescribe the bottom support so both sides of the interface have
    # active bulk history. The imposed acceleration is identically zero.
    motion[:, :12:3, 0] = .001 * np.arange(1, 25)[:, None]
    motion[:, :12:3, 1] = .2
    control = ResidentSolid(**args)
    reference = control.advance(.005, 24, motion=motion, record_contact=True)
    assert reference["R0_peeq"].max() > 0.
    assert reference["R1_dissipated_energy"].max() > 0.
    assert reference["gap_history"][0].min() > 0. and reference["gap_history"].min() < 0.
    candidate = ResidentSolid(**args, device=device)
    first = candidate.advance(.005, 13, motion=motion[:13], record_contact=True,
                              capture=device == "cuda")
    recovery = ResidentSolid(**args, device=device)
    recovery.restore(candidate.snapshot())
    last = recovery.advance(.005, 11, motion=motion[13:], record_contact=True,
                            capture=device == "cuda")
    errors = {}
    for key, ref in reference.items():
        actual = np.concatenate([first[key], last[key]]) if key.endswith("_history") else last[key]
        np.testing.assert_allclose(actual, ref, atol=1.e-11, rtol=1.e-10)
        errors[key] = float(np.max(abs(actual - ref)))
    return dict(max_abs=errors, peak_peeq=float(reference["R0_peeq"].max()),
                peak_contact_force=float(np.linalg.norm(reference["force_history"], axis=-1).max()),
                recovery=recovery.storage.stats)


def qualify(device="cuda", *, points=32769, repeats=3):
    """Independent FP64 operators. The full installed Newton gate is verify_gpu.py."""
    results = {"device": device, "hex_impact": _hex_impact(device)}
    for table in (False, True):
        key = "tabulated" if table else "linear"
        results[key] = material(points, device, repeats, tabulated=table, factored=True)
    results["cpu_sparse"] = check_lu(None)
    results["sparse_corrections"] = sparse_corrections(device, repeats)
    results["sparse_repeated"] = sparse_corrections(device, repeats, repeated=True)
    if device == "cuda":
        import torch
        results.update(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                       cuda=torch.version.cuda, cuda_sparse=check_lu(_cudss.PACKAGE))
    return results
