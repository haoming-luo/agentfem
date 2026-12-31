# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in device acceptance against an installed AgentFEM. No downloads or CPU fallback."""

import argparse
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

import agentfem
from agentfem import constitutive, fields, mesh, models, solvers, studies
from agentfem.backends import _cudss
from verify_gpu_operators import (
    compare, _check_sparse, check_lu, check_factor_invalidation, material,
    sparse_corrections, sparse_tension,
)
import j2
import nonlinear_verification as reference


def hardware(device):
    import dolfinx
    from mpi4py import MPI

    if MPI.COMM_WORLD.size != 1 or not __debug__:
        raise RuntimeError("Run on one rank without -O so all reference checks are active.")
    result = dict(device=device, platform=platform.platform(), agentfem=agentfem.__version__,
                  module=agentfem.__file__, python=platform.python_version(),
                  numpy=np.__version__, scipy=version("scipy"), dolfinx=dolfinx.__version__,
                  petsc=dolfinx.has_petsc, threads={k: os.getenv(k) for k in
                  ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    if device == "cpu":
        return result
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"{device} qualification requires a working PyTorch installation.") from exc
    result["torch"] = torch.__version__
    result["torch_cpu_threads"] = torch.get_num_threads()
    if device == "mps":
        if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise RuntimeError("Need Apple MPS with CPU fallback disabled.")
        result["scope"] = "Exploratory FP32 material expression only. FEM remains on CPU."
    else:
        if not torch.version.cuda or not torch.cuda.is_available():
            raise RuntimeError("NVIDIA CUDA is required. CPU and other devices cannot qualify.")
        if torch.cuda.current_device() != 0 or torch.cuda.device_count() != 1:
            raise RuntimeError("Select one GPU with CUDA_VISIBLE_DEVICES.")
        try:
            result["nvmath"] = version("nvmath-python")
        except PackageNotFoundError as exc:
            raise RuntimeError("CUDA qualification requires nvmath-python and cuDSS.") from exc
        _cudss.driver()
        props = torch.cuda.get_device_properties(0)
        result.update(gpu=props.name, memory_bytes=props.total_memory,
                      capability=torch.cuda.get_device_capability(0), cuda=torch.version.cuda)
    return result


def solid(n, package):
    # Unit cube, zero Poisson ratio. Exact u_x = x/1000, U = 1/2000.
    domain = mesh.cuboid((0.,)*3, (1.,)*3, (n,)*3, cell_type="hexahedron")
    model = models.create(study=studies.static_solid(dimension=3), mesh=domain)
    u = model.field(fields.displacement(domain))
    model.material(constitutive.isotropic_elastic(young=1000., poisson=0., density=1.))
    model.fix(u, on=mesh.face(domain, axis="x", value=0., tag=1))
    model.traction((1., 0., 0.), on=mesh.face(domain, axis="x", value=1., tag=2))
    step = model.step(target=u, solver_options=solvers.direct_solver(package=package))
    with _cudss.measure() as stats:
        result = step.solve_result()
    _check_sparse(stats, package == _cudss.PACKAGE)
    info = step.problem.last_solve_info
    assert info.converged and np.isfinite(info.residual_norm)
    if package and info.kind != "nvidia_cudss_direct":
        raise AssertionError("Requested cuDSS was not used.")
    xyz = u.value.function_space.tabulate_dof_coordinates()
    evidence = dict(solver_residual_norm=float(info.residual_norm),
                    relative_force_balance_error=float(result.quantity("relative_force_balance_error")),
                    work=float(result.quantity("external_work")),
                    **({"cudss": stats} if package else {}))
    return (u.value.x.array.copy().reshape(-1, 3), xyz, result.quantity("strain_energy"),
            result.quantity("reaction_force_resultant"), evidence)


def check_solid(values, cpu):
    u, xyz, energy, force, evidence = values
    assert np.isfinite(u).all() and np.isfinite(xyz).all()
    assert 0. <= evidence["solver_residual_norm"] <= 1.e-8
    assert 0. <= evidence["relative_force_balance_error"] <= 1.e-8
    np.testing.assert_allclose(evidence["work"], energy, rtol=1.e-8)
    np.testing.assert_allclose(xyz, cpu[1], rtol=0., atol=1.e-12)
    np.testing.assert_allclose(energy, cpu[2], rtol=1.e-8)
    np.testing.assert_allclose(force, cpu[3], atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(u, xyz * [.001, 0., 0.], rtol=1.e-8, atol=1.e-12)
    np.testing.assert_allclose(u, cpu[0], rtol=1.e-8, atol=1.e-12)
    np.testing.assert_allclose(energy, .0005, rtol=1.e-8)
    np.testing.assert_allclose(force, [-1., 0., 0.], atol=1.e-8, rtol=0.)


def _cycle_checks(step, values, tangents):
    """Check accepted equilibrium and tangent using the uniaxial control."""
    policy = step.solver_options
    # The 3 x 2 x 2 Q1 specimen has uniform traction on both end faces.
    # Equal and opposite support errors can cancel in the resultant.
    x, y, z = values["nodes"].T
    area = np.where(np.isclose(y, .1), .1, .05) * np.where(np.isclose(z, .05), .05, .025)
    normal = np.isclose(x, 1.).astype(float) - np.isclose(x, 0.)
    expected = np.zeros_like(values["RF"])
    expected[:, :, 0] = values["S"][:, :1, 0, 0] * (normal * area)
    reaction_error = max(reference.difference("force", actual, exact)
                         for actual, exact in zip(values["RF"], expected, strict=True))
    free = np.ones(step.solution.x.array.size, dtype=bool)
    for bc in step.bcs:
        free[bc.dof_indices()[0]] = False
    defects = np.linalg.norm(values["RF"].reshape(8, -1)[:, free], axis=1)
    iterations = []
    for item, defect in zip(step.accepted_increments, defects, strict=True):
        assert item.increment == len(iterations) + 1 and item.load_factor == item.increment / 8
        assert 0. <= item.initial_residual_norm < np.inf
        limit = policy.absolute_tolerance + policy.relative_tolerance * item.initial_residual_norm
        assert item.converged and np.isfinite(limit) and 0 < item.iterations <= policy.maximum_iterations
        assert 0. <= item.residual_norm <= limit and defect <= limit
        iterations.append(item.iterations)
    imbalance = float(np.max(np.abs(values["RF"].sum(axis=1))))
    closure = float(np.max(np.abs([e.energy_balance_error for e in step.energy_history])))
    assert imbalance <= 1.e-5 and closure <= 1.e-8

    # Check the full algorithmic tangent at all accepted stations. A centered
    # difference is meaningful only away from the yield touches at 2 and 5.
    assert sorted(tangents) == list(range(1, 9))
    smooth = []
    corner = np.argmax(values["nodes"].sum(axis=1))
    direction = np.array([[.7, .1, -.3], [.1, -.2, .4], [-.3, .4, .15]])
    h = 1.e-8
    errors, differences = [], []
    for increment, field in tangents.items():
        i = increment - 1
        strain = np.diag(values["U"][i, corner] / values["nodes"][corner])
        old = None if not i else constitutive.J2PlasticState(
            values["PE"][i-1, 0], values["PEEQ"][i-1, 0])
        point = step.material.update(strain, old)
        exact = point.algorithmic_tangent
        scale = np.max(np.abs(exact))
        assert field.shape == (len(values["points"]), *exact.shape)
        errors.append(float(np.max(np.abs(field - exact)) / scale))
        assert errors[-1] <= 1.e-9
        if increment in (2, 5):
            continue
        smooth.append(increment)
        assert point.elastic == (increment not in (3, 6))
        plus = step.material.update(strain + h * direction, old)
        minus = step.material.update(strain - h * direction, old)
        delta = (plus.stress - minus.stress) / (2 * h)
        action = np.einsum("pijkl,kl->pij", field, direction)
        differences.append(float(np.max(np.abs(action - delta)) / scale))
        assert differences[-1] <= 1.e-8
    return dict(iterations=iterations, max_free_residual=float(defects.max()),
                right_reaction_N=values["RF"][:, normal > 0., 0].sum(axis=1).tolist(),
                internal_energy_J=values["energy"][:, -1].tolist(),
                max_nodal_reaction_error_N=reaction_error, directional_increments=sorted(smooth),
                max_force_imbalance=imbalance, max_energy_balance_error=closure,
                tangent_increments=sorted(tangents), max_relative_tangent_error=max(errors),
                max_relative_directional_error=max(differences))


def cycle(*, material_cuda, solve_cuda, tabulated, counters, checks):
    started = perf_counter()
    step = j2.specimen()
    if tabulated:
        # The same independent uniaxial solution, crossing several table
        # segments on loading and reloading. No alternate model or mesh.
        knots = (0., .0004, .0015, .003)
        curve = constitutive.TabulatedIsotropicHardening(
            knots, tuple(200.e6 + 10.e9 * p for p in knots))
        step.material = constitutive.J2TabulatedIsotropicHardening(200.e9, .3, curve)
    if solve_cuda:
        step.solver_options = replace(step.solver_options,
                                      linear_solver=solvers.direct_solver(package=_cudss.PACKAGE))
    tangents, frames = {}, []

    def observe(event):
        if event.kind == "increment_converged":
            point = step.state
            energy = step.energy_history[-1]
            tangents[event.increment] = point.tangent.values.copy()
            frames.append(dict(
                U=step.solution.x.array.copy().reshape(-1, 3),
                RF=step.reaction_field().x.array.copy().reshape(-1, 3),
                S=point.stress.values.copy(), PE=point.plastic_strain.values.copy(),
                PEEQ=point.equivalent_plastic_strain.values.copy().reshape(-1),
                energy=np.array([energy.elastic_strain_energy, energy.isotropic_hardening_energy,
                                 energy.plastic_dissipation, energy.internal_energy]),
            ))

    with (
        patch.object(step, "progress", observe),
        patch.dict(os.environ, AGENTFEM_J2_DEVICE="cuda" if material_cuda else "cpu"),
        _cudss.measure() as stats,
    ):
        # Use actual multi-increment solves. An observer must not turn each
        # accepted increment into a separate checkpoint and solver lifetime.
        step.solve(until=5 / 8)
        reason = reference.reject(step, "extension")
        step.solve()
        values = {key: np.stack([frame[key] for frame in frames]) for key in frames[0]}
        values["nodes"] = step.solution.function_space.tabulate_dof_coordinates().copy()
        values["points"] = step.state.stress.owned_physical_points.reshape(-1, 3)
    checks["solve_ms"] = (perf_counter() - started) * 1000
    _check_sparse(stats, solve_cuda)
    attempts = step.attempted_increments
    rejected, = (item for item in attempts if not item.converged)
    assert rejected.load_factor == .75 and rejected.rejection_reason == reason
    checks["rejected_iterations"] = rejected.iterations
    corrections = sum(item.iterations for item in attempts)
    if solve_cuda:
        # A single CUDA probe or partly CPU-routed attempt is insufficient.
        assert stats["factorizations"] + stats["numeric_reuses"] == corrections <= stats["solves"]
        assert stats["plans"] == stats["reduction_builds"] == 3
        assert stats["reuses"] + stats["numeric_reuses"] == stats["reduction_reuses"] == corrections - 3
        assert stats["reused_index_bytes"] > 0
        checks["cudss"] = stats
    reference.validate(values)
    checks.update(_cycle_checks(step, values, tangents))
    summary = step.state.summary()
    assert summary["integration_device"] == ("cuda" if material_cuda else "cpu")
    assert summary["tangent_storage"] == "isotropic_radial_return_8"
    if material_cuda:
        counters.update(summary["device_transfers"])
        assert counters["allocations"] == 1 and counters["downloads"] >= corrections + len(attempts)
        assert counters["history_hits"] > 0
    algebra = step.summary()["equilibrium"]["algebra"]
    assert algebra in ((_cudss.ALGEBRA,) if solve_cuda else ("petsc_ksp", "scipy.sparse.linalg.splu"))
    checks.update(algebra=algebra, integration_device=summary["integration_device"])
    return values, reason


def cycle_matrix(device, tabulated, repeats):
    """Same physical cycle with the material and solver providers varied independently."""
    modes = {"cpu": (False, False)}
    if device == "cuda":
        modes.update(material_only=(True, False), solve_only=(False, True), combined=(True, True))
    counters, errors, checks = {}, {}, {}
    solve_times = {name: [] for name in modes}
    rejection = None
    quantities = {"U": "U", "RF": "force", "S": "S", "PE": "E", "PEEQ": "E", "energy": "energy"}

    def verify(actual, reference_cycle):
        nonlocal rejection
        values, reason = actual
        rejection = reason
        cpu, rejected = reference_cycle
        assert reason == rejected
        for field, kind in quantities.items():
            # Retain the per-location history check and guard low-load frames
            # against being masked by the peak response at the same point.
            error = reference.difference(kind, values[field], cpu[field])
            for frame, control in zip(values[field], cpu[field], strict=True):
                reference.difference(kind, frame, control)
            errors[field] = max(errors.get(field, 0.), error)

    def measure(name):
        material_cuda, solve_cuda = modes[name]
        counters[name], checks[name] = {}, {}
        data = cycle(material_cuda=material_cuda, solve_cuda=solve_cuda, tabulated=tabulated,
                     counters=counters[name], checks=checks[name])
        solve_times[name].append(checks[name].pop("solve_ms"))
        return data

    tasks = {name: (lambda name=name: measure(name)) for name in modes}
    timings = compare(tasks, repeats, verify)
    for name, times in solve_times.items():
        timings[name].update(solve_first_ms=times[0], solve_samples_ms=times[1:],
                             solve_median_ms=median(times[1:]))
    scope = ("Solve includes specimen creation, five increments, a separate rejected trial, "
             "three recovery increments, "
             "tangent snapshots and host observations. Outer timing also includes "
             "analytical and finite-difference checks. Cross-mode comparisons are excluded.")
    return dict(increments=8, rollback=rejection, timing=timings, timing_scope=scope,
                max_abs=errors, checks=checks,
                transfers={name: stats for name, stats in counters.items() if stats})


def coupled_creep(cuda):
    """Existing insulated hold with feedback, two rejected trials and SI reference."""
    import creep
    import history_verification

    step = creep.specimen()
    if cuda:
        step.solver_options = replace(step.solver_options,
                                      linear_solver=solvers.direct_solver(package=_cudss.PACKAGE))
    name = "creep-adiabatic"
    values = history_verification.history(lambda: step, name, retry=True)
    history_verification.validate(values, name)
    if cuda:
        assert step.summary()["equilibrium"]["algebra"] == _cudss.ALGEBRA
    return values


def dynamic_controls(cuda):
    """Cross-check the installed structural oracle and sparse-factor lifetime."""
    from structural_checks import oscillator
    from agentfem import solvers

    options = solvers.direct_solver(package=_cudss.PACKAGE) if cuda else None
    checks = {}
    for method in ("newmark", "generalized_alpha"):
        with _cudss.measure() as stats:
            residual = oscillator(method, .7, .01, solver_options=options)
        checks[method] = {"peak_residual_N": float(residual)}
        if cuda:
            # One mass solve at t=0, then one effective factor for five steps.
            assert stats["factorizations"] == stats["plans"] == stats["frees"] == 2
            assert stats["solves"] == 6
            checks[method]["cudss"] = stats
        else:
            assert stats["plans"] == stats["solves"] == 0
    return checks


def run(args):
    if not __debug__:
        raise RuntimeError("Qualification requires Python assertions. Disable optimized mode.")
    result = {"environment": hardware(args.device)}
    result["weighted_dynamics"] = {"cpu": dynamic_controls(False)}
    result["sparse_controls"] = {"cpu": check_lu(None)}
    result["sparse_measurement_scope"] = (
        "Host API times and operand payloads, excluding plan placeholders. "
        "Reused index bytes describe shared host CSR arrays, excluding device traffic. "
        "Per-mode counters describe the last complete run, including rejected trials.")
    result["sparse_tension"] = sparse_tension(args.device, args.repeats)
    result["sparse_corrections"] = sparse_corrections(args.device, args.repeats)
    result["sparse_repeated"] = sparse_corrections(args.device, args.repeats, repeated=True)
    checks = {}

    def solve(name, package):
        data = solid(args.cells, package)
        u, xyz, energy, force, evidence = data
        checks[name] = dict(**evidence, strain_energy=float(energy), reaction=np.asarray(force).tolist(),
                            max_displacement_error=float(np.max(np.abs(u - xyz * [.001, 0., 0.]))))
        return data

    tasks = {"cpu": lambda: solve("cpu", None)}
    if args.device == "cuda":
        result["weighted_dynamics"]["cuda"] = dynamic_controls(True)
        result["sparse_controls"]["cuda"] = check_lu(_cudss.PACKAGE)
        result["factor_invalidation"] = check_factor_invalidation()
        tasks["cuda"] = lambda: solve("cuda", _cudss.PACKAGE)
    result["linear"] = dict(dofs=3*(args.cells + 1)**3,
                            timing=compare(tasks, args.repeats, check_solid), checks=checks)
    result["material"] = material(args.points, args.device, args.repeats)
    if args.device != "mps":
        result["tabulated_material"] = material(args.points, args.device, args.repeats, tabulated=True)
        for name, tabulated in (("factored", False), ("factored_table", True)):
            result[name] = material(args.points, args.device, args.repeats,
                                    factored=True, tabulated=tabulated)
    if args.device != "cpu":
        import neural_material_probe
        result["neural"] = neural_material_probe.benchmark(
            args.device, min(args.points, 32768), args.repeats, compare)
    for key, tabulated in (("j2", False), ("j2_table", True)):
        result[key] = cycle_matrix(args.device, tabulated, args.repeats)
    cpu = coupled_creep(False)
    result["thermal_creep"] = dict(increments=len(cpu["T"]), rejected_trials=2,
                                   maximum_kelvin=float(cpu["T"].max()))
    if args.device == "cuda":
        gpu = coupled_creep(True)
        quantities = {"U": "U", "RF": "force", "S": "S", "CE": "E", "CEEQ": "E",
                      "energy": "energy", "heat": "energy"}
        np.testing.assert_allclose(gpu["T"], cpu["T"], rtol=0., atol=1.e-8)
        result["thermal_creep"]["max_abs"] = {
            **{field: reference.difference(kind, gpu[field], cpu[field])
               for field, kind in quantities.items()},
            "T": float(np.max(np.abs(gpu["T"] - cpu["T"]))),
        }
        result["performance_targets_met_on_this_workload"] = {
            "linear_2x": result["linear"]["timing"]["cuda"]["speedup_vs_cpu"] >= 2.,
            "material_5x": result["material"]["timing"]["cuda"]["speedup_vs_cpu"] >= 5.,
            "tabulated_5x": result["tabulated_material"]["timing"]["cuda"]["speedup_vs_cpu"] >= 5.,
            "neural_5x": result["neural"]["timing"]["cuda"]["speedup_vs_cpu"] >= 5.,
        }
    result["nvidia_verified"] = args.device == "cuda"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], required=True)
    parser.add_argument("--cells", type=int, default=6, help="elements per edge")
    parser.add_argument("--points", type=int, default=32768)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.cells, args.repeats) < 1 or args.points < 8:
        parser.error("Use positive sizes and at least eight material points.")
    if args.output.exists():
        parser.error("Choose a fresh output file so stale evidence cannot be reused.")
    result = run(args)
    text = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
