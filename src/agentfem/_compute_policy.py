# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Select one implementation before lowering. Never switch during a solve."""

from dataclasses import replace


def _restriction(model, request):
    from mpi4py import MPI
    from . import constraints

    value = getattr(request.target, "value", request.target)
    space = getattr(value, "function_space", None)
    if MPI.COMM_WORLD.size != 1 or getattr(getattr(space, "mesh", None), "comm", MPI.COMM_WORLD).size != 1:
        return "multiple_ranks"
    if getattr(getattr(getattr(value, "x", None), "array", None), "dtype", None) != "float64":
        return "requires_float64_field"
    assets = request.option("constraints")
    if assets is None:
        assets = model.constraints
    if hasattr(assets, "__next__"):
        return "uninspectable_constraints"
    for asset in constraints.constraint_assets(assets):
        if getattr(constraints.constraint_capabilities(asset), "enforcement", None) == "exact_multi_point_constraint":
            return "exact_mpc"
    return None


# Only successful automatic probes live for this process and device signature.
# Manual requests and doctor always run a fresh check.
_probed = {}


def probe_failure(name, trial=None):
    import os
    from ._gpu_probe import probe
    from .backends import _cudss
    machine = (trial or {}).get("machine")
    key = os.getpid(), name, machine, probe
    if machine and key in _probed:
        return None
    with _cudss.measure():
        check = probe(name)[name]
    if check["status"] != "passed":
        return check
    if machine:
        if len(_probed) >= 16:
            _probed.clear()
        _probed[key] = True
    return None


def cuda_solver(backend):
    from . import solvers
    from .backends._cudss import PACKAGE
    solver = solvers.direct_solver(package=PACKAGE)
    return solvers.newton(linear_solver=solver) if backend == "newton" else solver


def resolve(model, request, provider):
    """One decision for both capability inspection and the executable Step."""
    mode = request.compute
    if mode not in ("auto", "cpu", "gpu"):
        raise ValueError("AFM-COMPUTE: compute must be auto, cpu or gpu.")
    backend = getattr(provider, "compute_backend", None)
    resident = backend == "resident"
    operation = "resident_dynamics" if resident else ("sparse_solve" if backend else "provider")
    decision = dict(requested=mode, operation=operation)

    def selected(device, reason, **evidence):
        if mode != "auto" and device != mode:
            raise ValueError(f"AFM-COMPUTE: compute={mode} conflicts with {reason}.")
        return request, dict(decision, selected=device, reason=reason, **evidence)

    kernel = request.option("execution_kernel")
    solver = request.option("solver_options")
    if provider.name == "j2_small_strain_static":
        import os
        if os.environ.get("AGENTFEM_J2_DEVICE") == "cuda":
            if mode == "cpu":
                raise ValueError("AFM-COMPUTE: compute=cpu conflicts with AGENTFEM_J2_DEVICE=cuda.")
            decision["material_device"] = "cuda"
    if resident and kernel.device != "auto":
        return selected("gpu" if kernel.device == "cuda" else "cpu", "explicit_kernel")
    if solver is not None:
        from .backends._cudss import uses_cuda
        linear = getattr(solver, "linear_solver", solver)
        return selected("gpu" if uses_cuda(linear) else "cpu", "explicit_solver")
    if backend is None or request.option("executor") is not None:
        return selected("cpu", "provider_default")

    from . import _compute_learning as learning, _compute_profile as profile
    evidence = {}
    choice, reason = mode, "requested"
    observe = (mode == "auto" and not profile._measuring.get()
               and provider.name in ("linear_static_operators", "resident_solid_explicit", "j2_small_strain_static")
               and "material_device" not in decision
               and learning.available(resident))
    # Internal capability checks during a calibration must not consult old timings.
    if mode == "auto" and (profile._measuring.get() or (not observe and not profile.has_local_profiles())):
        choice, reason = "cpu", "uncalibrated"
    elif mode != "cpu" or profile._measuring.get():
        restriction = _restriction(model, request)
        if restriction:
            choice, reason = "cpu", restriction
        elif mode == "auto" or profile._measuring.get():
            evidence = profile.select(model, request, provider)
            if mode == "auto":
                if observe and evidence.get("reason") == "uncalibrated":
                    try:
                        from ._compute_workloads import solid
                        base = evidence["workload"]
                        identity = solid(model, request, provider, base)
                        evidence = learning.plan(identity, base, resident=resident) or evidence
                        if backend == "newton" and "observations" in evidence:
                            decision["operation"] = "j2_newton"
                    except Exception:
                        # Optional history cannot prevent a normal CPU solve.
                        pass
                reason = evidence.pop("reason")
                choice = "gpu" if reason in ("verified_local_gain", "observing_gpu") else "cpu"

    if choice == "gpu":
        name = "nvidia_cudss"
        if resident:
            name = "resident_finite_graph" if kernel.capture else "resident_explicit_cuda"
        check = probe_failure(name, evidence.get("learning"))
        if check:
            if mode == "gpu":
                raise RuntimeError(f"AFM-COMPUTE: {name} {check['status']}: {check.get('reason', '')}")
            evidence.pop("learning", None)
            choice, reason = "cpu", "device_probe_" + check["status"]
    if resident:
        adjusted = replace(kernel, device="cuda" if choice == "gpu" else "cpu",
                           capture=choice == "gpu" and kernel.capture)
        request = replace(request, options=dict(request.options, execution_kernel=adjusted))
    elif choice == "gpu":
        request = replace(request, options=dict(request.options, solver_options=cuda_solver(backend)))
    return selected(choice, reason, **evidence)
