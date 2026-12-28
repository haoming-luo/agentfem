# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check refreshed operators against independent small ODEs on a uniform field."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem import fields, mesh, operators, problems, solvers, state, time
from agentfem.backends import _cudss
from agentfem.input_effects import TimeInputUpdate


def specimen(method, package):
    domain = mesh.rectangle((0., 0.), (1., 1.), (4, 3), comm=MPI.COMM_SELF)
    w = fields.scalar_unknown(domain, name="response")
    rate, load = fem.Constant(domain, 1.), fem.Constant(domain, 0.)
    dt, count = .125, 8
    mass = operators.mass_operator(w)
    stiffness = operators.from_ufl(rate * w.trial * w.test * ufl.dx, name="K")
    source = operators.from_ufl(load * w.test * ufl.dx, name="ramp")
    params = None if method == "euler" else getattr(time, method)()

    def update(t):
        # Two consecutive increments have identical matrices and different loads.
        rate.value = float(1 + int(np.ceil(t / (2 * dt))))
        load.value = t

    common = dict(dt=dt, steps=count, stiffness=stiffness, progress=False,
                  operator_policy="refresh_each_step", solver_options=solvers.direct_solver(package=package),
                  update_load=TimeInputUpdate(update, effects="operator"))
    if params is None:
        previous = fem.Function(w.value.function_space)
        step = problems.first_order_transient_run(
            current=w.value, previous=previous, capacity=mass, source=source,
            history=operators.from_ufl(previous * w.test * ufl.dx, name="history"), **common)
    else:
        step = problems.implicit_dynamics(
            state=state.second_order_state(w.value), mass=mass, damping=operators.scale(mass, .6),
            force=source, parameters=params, **common)
    return step


def response(step):
    """Eliminate the common mass matrix and solve the three scalar equations."""
    p = getattr(step, "parameters", None)
    dt = step.dt
    u = v = a = 0.
    for i in range(1, step.steps + 1):
        k = 2 + (i - 1) // 2
        if p is None:
            u = (u + dt * i * dt) / (1 + dt * k)
            continue
        f, m = p.alpha_f, p.alpha_m
        u, v, a = np.linalg.solve(
            [[1., 0., -p.beta * dt**2], [0., 1., -p.gamma * dt],
             [(1 - f) * k, (1 - f) * .6, 1 - m]],
            [u + dt * v + dt**2 * (.5 - p.beta) * a, v + dt * (1 - p.gamma) * a,
             dt * (i - f) - f * (k * u + .6 * v) - m * a])
    if p is None:
        return [step.current.x.array], [u]
    return [field.value.x.array for field in (step.state.u, step.state.v, step.state.a)], [u, v, a]


def check(method):
    cpu, candidate = (specimen(method, package) for package in ("mumps", _cudss.PACKAGE))
    cpu.run()
    with _cudss.measure() as counters:
        candidate.run()
    fields_cpu, exact = response(cpu)
    fields_gpu, _ = response(candidate)
    errors = []
    for control, result, oracle in zip(fields_cpu, fields_gpu, exact, strict=True):
        np.testing.assert_allclose(control, oracle, rtol=0., atol=2.e-12)
        np.testing.assert_allclose(result, oracle, rtol=0., atol=2.e-12)
        errors.append(float(np.max(np.abs(control - result))))
    expected = dict(plans=1, frees=1, factorizations=4, numeric_reuses=4, solves=8)
    if any(counters.get(k) != v + (counters["refinements"] if k == "solves" else 0)
           for k, v in expected.items()):
        raise AssertionError(dict(counters))
    return dict(max_abs=errors, sparse=dict(counters))


def mixed(name, lu):
    import mixed_equations as equations

    problem, _, _ = getattr(equations, name)(8)
    problem.solver_options = lu
    result = problem.solve_result()
    result.verify().require()
    return [equations.ordered(result.field(k), 8) for k in problem.unknown.component_names]


def exchange(lu, restart):
    import coupled_fields as fields3
    from agentfem import results

    def build():
        step, _, dx = fields3.model(8, 1., 1.)
        step.update_load = time.input_update(
            step.update_load, effects="rhs", identity={"law": "manufactured-three-field", "source_k": 1.})
        step.problem.solver_options = solvers.newton(linear_solver=lu)
        return step, dx

    step, dx = build()
    if restart:
        step.run(until_step=2)
        accepted = step.current.x.array.copy()
        step.problem.solver_options = solvers.newton(
            linear_solver=lu, maximum_iterations=1, error_if_not_converged=False)
        try:
            step.run()
        except RuntimeError as exc:
            if "AFM-NEWTON-FAILED" not in str(exc):
                raise
        else:
            raise AssertionError("An unconverged trial was accepted.")
        assert step.completed_steps == 2
        for field in (step.current, step.previous):
            np.testing.assert_array_equal(field.x.array, accepted)
        step.problem.solver_options = solvers.newton(linear_solver=lu)
        with TemporaryDirectory() as folder:
            path = step.save_checkpoint(Path(folder) / "exchange")
            step, dx = build()
            step.load_checkpoint(path)
            assert step.completed_steps == 2
    result = step.solve_result()
    values = [result.field(k) for k in fields3.NAMES]
    np.testing.assert_allclose(results.integral(sum(values), measure=dx), 3., atol=1.e-8, rtol=0.)
    return [v.x.array.copy() for v in values]


def wave(lu):
    import second_order as control

    system, w, update, _, _ = control.build(8)
    step = problems.second_order_transient_run(
        system, current=w, initial_velocity=lambda x: .6 * control.profile(x),
        dt=control.T / 16, steps=16, update_load=time.input_update(update, effects="rhs"),
        solver_options=lu, progress=False)
    step.run()
    return [v.value.x.array.copy() for v in (step.state.u, step.state.v, step.state.a)]


def check_pde(name):
    """Use the joint PDE branch's public manufactured models and result API."""
    from verify_gpu_operators import _check_sparse

    def run(package):
        lu = solvers.direct_solver(package=package)
        if name == "exchange":
            return exchange(lu, restart=package == _cudss.PACKAGE)
        if name == "wave":
            return wave(lu)
        return mixed(name, lu)

    control = run("mumps")
    with _cudss.measure() as stats:
        result = run(_cudss.PACKAGE)
    _check_sparse(stats, True)
    errors = []
    for actual, expected in zip(result, control, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1.e-9, atol=1.e-10)
        errors.append(float(np.max(np.abs(actual - expected))))
    return dict(max_abs=errors, sparse=dict(stats))


def plastic_cycle():
    """Stress in GPa. Reload a fully unloaded uniaxial J2 specimen, then release."""
    from agentfem import amplitudes, constitutive, models, steps, studies

    domain = mesh.cuboid((0.,)*3, (1., .2, .1), (3, 2, 2), cell_type="hexahedron")
    model = models.create(study=studies.static_solid(dimension=3, nonlinear=True), mesh=domain)
    u = model.field(fields.displacement(domain))
    model.material(constitutive.J2LinearIsotropicHardening(200., .30, .2, 10.))
    for i, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=i+1), component=i)
    values = np.array([0., .0005, .001, .00205, .001, .00205, .0031, .00255, .002])
    model.fix(u, on=mesh.face(domain, axis="x", value=1., tag=11), component=0, value=values.max())
    path = amplitudes.tabular(np.linspace(0., 1., len(values)), values / values.max())
    return model.step(target=u, amplitude=path, incrementation=steps.fixed(8), progress=False)


def scalar_source(load):
    domain = mesh.rectangle((0., 0.), (1., 1.), (8, 8), comm=MPI.COMM_SELF)
    w = fields.scalar_unknown(domain, name="response")
    source = operators.from_ufl(fem.Constant(domain, float(load)) * w.test * ufl.dx, name="F")
    return problems.linear_system(operators.mass_operator(w), source, unknown=w)


def _checks(name, step, result):
    """Independent observations, including history, work and both mixed components."""
    if name == "newton":
        assert len(step.last_solve_info.increments) == len(step.last_solve_info.attempts) == 8
        q = step.state
        np.testing.assert_allclose(q.equivalent_plastic_strain.values, .002, atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(q.stress.values, 0., atol=1.e-10)
        return [step.solution.x.array, step.reaction_field().x.array, q.stress.values,
                q.equivalent_plastic_strain.values, q.plastic_strain.values,
                [i.iterations for i in step.last_solve_info.increments],
                [[x.internal_energy, x.isotropic_hardening_energy, x.plastic_dissipation] for x in step.energy_history]]
    if name in ("material", "contact"):
        state = step.residual.latest
        actual = result.metadata["resident_execution"]
        assert actual["completed"] == 24 and not actual["measurements"]["rejected_windows"]
        keys = ["u", "v", "a", "stress", "reaction"]
        if name == "material":
            assert np.max(state["peeq"]) > 0.
            keys += ["plastic", "peeq"]
        else:
            assert np.sum(state["friction_work"]) > 0. and np.linalg.norm(state["contact_force"]) > 0.
            keys += ["gaps", "contact_force", "tangential_force", "slip_increment", "friction_work"]
        return [state[k] for k in keys]
    result.verify().require()
    if name == "mixed":
        return [result.field(k).x.array for k in step.unknown.component_names]
    x = step._solution().x.array
    np.testing.assert_allclose(x, 2. if name == "changed" else 1., atol=1.e-10, rtol=0.)
    return [x]


def _qualify_cold(sample, resident):
    """The acceptance harness alone explicitly checks the runtime after a deferral."""
    if sample["reason"] != "cold_start_budget":
        return False
    from time import perf_counter
    from agentfem._gpu_probe import probe
    from agentfem._compute_learning import _runtime_loaded
    assert sample["selected"] == "cpu" and not sample["calls"] and not _runtime_loaded(resident)
    key = "resident_finite_graph" if resident else "nvidia_cudss"
    started = perf_counter()
    assert probe(key)[key]["status"] == "passed" and _runtime_loaded(resident)
    sample["qualification_probe_ms"] = (perf_counter() - started) * 1000
    return True


def extended_cases(*, cpu_only=False):
    """Each solve runs on a fresh model. Keep the runtime warm between cases."""
    import os
    import sys
    from time import perf_counter
    from unittest.mock import patch
    import mixed_equations
    import verify_resident_project as project

    def kernel():
        return time.ResidentExecution(capture=True)

    for name, build in (
        ("newton", plastic_cycle),
        ("mixed", lambda: mixed_equations.coupled(8)[0]),
        ("material", lambda: project._step(project.J2, kernel())),
        ("contact", lambda: project._impact_step(kernel(), sliding=True)),
        ("scalar", lambda: scalar_source(1.)),
    ):
        history = []
        error = 0.
        with TemporaryDirectory() as directory, patch.dict(os.environ, AGENTFEM_STATE_HOME=directory):
            for i in range(2 if cpu_only else 10):
                before = set(sys.modules)
                start = perf_counter()
                step = build()
                with _cudss.measure() as stats:
                    result = step.solve_result()
                wall = (perf_counter() - start) * 1000
                if i == 0:
                    assert not {"nvmath", "cuda.bindings.runtime", "torch"}.intersection(set(sys.modules) - before)
                values = [np.array(x, dtype=float) for x in _checks(name, step, result)]
                if not i:
                    reference = values
                for x, y in zip(values, reference, strict=True):
                    assert x.shape == y.shape and x.size and np.isfinite(x).all()
                    np.testing.assert_allclose(x, y, atol=1.e-10, rtol=1.e-9)
                    error = max(error, float(np.max(np.abs(x-y))))
                decision = result.metadata.get("execution_context", {}).get("compute", {})
                obs = result.metadata.get("compute_observation")
                calls = stats["solves"]
                assert stats["plans"] == stats["frees"] and stats["max_backward_error"] <= 1.e-9
                if name in ("material", "contact"):
                    calls = result.metadata["resident_execution"]["measurements"].get("graph_replays", 0)
                row = dict(index=decision.get("observations", i), selected=decision.get("selected", "cpu"),
                           reason=decision.get("reason"),
                           calls=calls, observation=obs, auto_ms=wall)
                assert (calls > 0) == (row["selected"] == "gpu")
                history.append(row)
                if not cpu_only and _qualify_cold(row, name in ("contact", "material")):
                    continue
                if not cpu_only and (not obs or obs["status"] != "recorded"):
                    break
            check = dict(name=name, history=history, max_abs=error, values=sum(x.size for x in values))
            if name == "scalar":
                with _cudss.measure() as stats:
                    step = scalar_source(2.)
                    result = step.solve_result()
                _checks("changed", step, result)
                assert not stats["solves"]
                check["changed_load"] = result.metadata.get("execution_context", {}).get("compute", {}).get("reason")
            print("AFM_DISPATCH", json.dumps(check, allow_nan=False), flush=True)
            yield check


def check_dispatch(n, *, wave=False, learn=False):
    """Compare full Step calls, then verify an ordinary default solve."""
    import os
    import weakref
    from time import perf_counter
    from unittest.mock import patch
    from agentfem import constitutive, models, platforms, studies

    errors, reference, differences = [], {}, {}
    samples, memory = [], []

    count = 128

    def build(device="auto"):
        domain = mesh.cuboid((0.,)*3, (1.,)*3, (n,)*3, cell_type="hexahedron")
        study = studies.dynamic_solid(dimension=3, method="explicit") if wave else studies.static_solid(dimension=3)
        model = models.create(study=study, mesh=domain)
        u = model.field(fields.displacement(domain))
        model.material(constitutive.isotropic_elastic(young=1. if wave else 1000., poisson=0., density=1.))
        model.fix(u, on=mesh.face(domain, axis="x", value=0., tag=1))
        if wave:
            initial = state.second_order_state(u)
            x = initial.v.function_space.tabulate_dof_coordinates()[:, 0]
            initial.v.x.array[::3] = 1.e-4 * np.sin(np.pi * x / 2)
            step = model.step(target=u, state=initial, dt=1/count, steps=count, progress=False,
                              execution_kernel=time.ResidentExecution(capture=True), compute=device)
            if device == "gpu":
                samples.append(weakref.ref(step))
            return step
        model.traction((1., 0., 0.), on=mesh.face(domain, axis="x", value=1., tag=2))
        return model.step(target=u, compute=device)

    def quantities(result):
        u = result.field("Displacement")
        xyz = u.function_space.tabulate_dof_coordinates()
        if wave:
            phase = 2*np.arcsin(n*np.sin(np.pi/(4*n))/count)
            exact = np.sin(np.pi * xyz / 2) * [1.e-4*np.sin(count*phase)/(count*np.sin(phase)), 0., 0.]
            errors.append(float(np.max(np.abs(u.x.array.reshape(-1, 3) - exact))))
            assert errors[-1] < 1.e-11
            return dict(displacement=u.x.array, reaction=result.field("RF"), stress=result.field("S"))
        exact = xyz * [.001, 0., 0.]
        diff = np.max(np.abs(u.x.array.reshape(-1, 3) - exact))
        energy = result.quantity("strain_energy")
        rf = result.quantity("reaction_force_resultant")
        np.testing.assert_allclose(rf, [-1., 0., 0.], atol=1.e-9, rtol=0.)
        np.testing.assert_allclose(energy, .0005, rtol=1.e-9)
        assert diff < 1.e-11
        errors.append(float(diff))
        return dict(displacement=u.x.array, reaction=rf, energy=energy)

    def observe(result):
        values = quantities(result)
        if wave and result.metadata["resident_execution"]["executed_device"] == "cuda":
            from torch import cuda
            memory.append([cuda.memory_allocated(), cuda.memory_reserved()])
        for name, value in values.items():
            if name not in reference:
                reference[name] = np.array(value, copy=True)
            other = np.asarray(value)
            assert other.shape == reference[name].shape and np.isfinite(other).all()
            delta = float(np.max(np.abs(other - reference[name])))
            differences[name] = max(differences.get(name, 0.), delta)
        return values

    def run(idle=None):
        free = platforms.compute_report(probe_gpu=True)["gpu"]["free_bytes"]
        start = perf_counter()
        step = build()
        with _cudss.measure() as stats:
            result = step.solve_result()
        wall = (perf_counter() - start) * 1000
        assert result.status == "completed"
        for name, value in observe(result).items():
            np.testing.assert_allclose(value, reference[name], rtol=1.e-9, atol=1.e-10, equal_nan=False)
        decision = result.metadata["execution_context"]["compute"]
        assert decision["requested"] == "auto"
        if wave:
            resident = result.metadata["resident_execution"]
            assert resident["completed"] == count
            assert (resident["executed_device"] == "cuda") == (decision["selected"] == "gpu")
            calls = resident["measurements"].get("graph_replays", 0)
            metrics = resident["measurements"]
            actual = dict(device=resident["executed_device"], completed=resident["completed"],
                          windows=metrics["committed_windows"], graph_windows=metrics["graph_windows"],
                          rejected=metrics["rejected_windows"], captures=metrics.get("graph_captures", 0),
                          allocated_reserved=list(memory), idle_before_auto=idle)
            if learn:
                actual.pop("allocated_reserved")
                actual.pop("idle_before_auto")
        else:
            calls = stats["solves"]
            info = step.problem.last_solve_info.as_dict()
            assert info["converged"] and np.isfinite(info["residual_norm"])
            actual = dict(solver=info["kind"], backend=info.get("backend"), plans=stats["plans"], frees=stats["frees"],
                          backward_error=stats["max_backward_error"])
        assert (calls > 0) == (decision["selected"] == "gpu")
        assert stats["plans"] == stats["frees"]
        return decision, dict(selected=decision["selected"], reason=decision["reason"], auto_ms=wall,
                              actual=actual, calls=calls, free_before_auto=free), result.metadata.get("compute_observation")

    with TemporaryDirectory() as directory, patch.dict(os.environ, AGENTFEM_STATE_HOME=directory):
        first = build().execution_context.compute
        assert first["reason"] == "uncalibrated"
        if learn:
            import gc
            history = []
            for _ in range(10):
                gc.collect()
                decision, sample, observation = run()
                assert decision.get("workload") == first.get("workload")
                history.append(dict(sample, observation=observation, index=decision.get("observations")))
                if _qualify_cold(history[-1], wave):
                    continue
                if not observation or observation["status"] != "recorded":
                    break
            evidence = dict(history=history)
        else:
            row = platforms.calibrate_compute(build, observe=observe)
            idle = None
            if wave:
                from torch import cuda
                assert len(samples) == 4 and all(item() is None for item in samples)
                idle = [cuda.memory_allocated(), cuda.memory_reserved()]
            decision, sample, _ = run(idle)
            assert decision["workload"] == row["workload"]
            evidence = dict(sample, cpu_ms=row["cpu_ms"], gpu_ms=row["gpu_ms"], calibrated_free=row["free_bytes"])
        return dict(evidence, dofs=3*(n+1)**3, operation=decision["operation"],
                    max_error=max(errors), checked=len(errors), max_vs_cpu=differences)


def dispatch_cases(*, learn=False):
    for n, wave in ((3, False), (12, False), (16, False), (16, True)):
        row = check_dispatch(n, wave=wave, learn=learn)
        print("AFM_DISPATCH", json.dumps(row, allow_nan=False), flush=True)
        yield row


def windows_host():
    """Run only against the installed native Windows package including its binaries."""
    import hashlib
    import platform
    import sys
    import sysconfig
    import dolfinx
    from agentfem import _compute_learning, platforms
    from agentfem.backends import _compiled_forms

    module = Path(_compute_learning.__file__).resolve()
    if (sys.platform != "win32" or sysconfig.get_platform() != "win-amd64"
            or dolfinx.has_petsc or MPI.COMM_WORLD.size != 1
            or not module.is_relative_to(Path(sysconfig.get_path("purelib")).resolve())):
        raise RuntimeError("Run the installed native Windows x64 serial package, outside WSL.")
    inventory = platforms.compute_report(probe_gpu=True)
    if inventory["gpu"]["status"] != "visible" or inventory["under_wsl"]:
        raise RuntimeError("Native Windows requires a visible CUDA device.")
    return dict(system=platform.system(), build=platform.version(), target=sysconfig.get_platform(),
                petsc=dolfinx.has_petsc, under_wsl=inventory["under_wsl"],
                gpu=inventory["gpu"], forms=_compiled_forms.probe(load=True),
                learner_sha256=hashlib.sha256(module.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pde", action="store_true", help="Include joint 0.6.2 PDE controls")
    parser.add_argument("--dispatch-only", action="store_true", help="Run just the four automatic device controls")
    parser.add_argument("--learn", action="store_true", help="Learn from normal Step calls, without calibration")
    parser.add_argument("--extended", action="store_true", help="Check nonlinear, material, contact and PDE learning")
    parser.add_argument("--native-windows", action="store_true", help="Qualify native installed Windows x64 CUDA")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.extended and (not args.learn or args.native_windows):
        parser.error("--extended needs --learn and a separate output from --native-windows")
    if args.native_windows:
        if args.pde or args.output.exists():
            parser.error("Use a new output path and omit --pde for native Windows qualification.")
        args.dispatch_only = args.learn = True
    if args.learn and (not args.dispatch_only or not __debug__):
        parser.error("--learn requires --dispatch-only and enabled assertions")
    report = {"windows": windows_host()} if args.native_windows else {}
    if not args.dispatch_only:
        for name in ("euler", "newmark", "generalized_alpha"):
            report[name] = check(name)
    if args.pde and not args.dispatch_only:
        for name in ("coupled", "fourth", "wave", "exchange", "stokes"):
            report[name] = check_pde(name)
    if args.dispatch_only or args.pde:
        from agentfem import platforms
        if args.dispatch_only or hasattr(platforms, "calibrate_compute"):
            report["dispatch"] = list(extended_cases() if args.extended else dispatch_cases(learn=args.learn))
            if args.extended:
                report["anchors"] = list(dispatch_cases(learn=True))
            if args.dispatch_only:
                import agentfem
                import dolfinx
                import platform
                import torch
                from importlib.metadata import version
                report["environment"] = dict(device=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                    agentfem=agentfem.__version__, nvmath=version("nvmath-python"), torch=torch.__version__,
                    module=agentfem.__file__, python=platform.python_version(), dolfinx=dolfinx.__version__,
                    numpy=np.__version__, scipy=version("scipy"), threads=torch.get_num_threads())
    if args.native_windows:
        from run_colab_gpu import check_windows
        report["environment"].pop("module")
        check_windows(report)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
