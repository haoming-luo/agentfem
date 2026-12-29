# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Scientific identity and acceptance fields for local timing observations."""

from ._compute_profile import _digest
from .time._resident_state import fingerprint


def solid(model, request, provider, base):
    """A family may share a linear operator. Each load still owns its answer."""
    from .boundary_models.deformable_pair import DeformableContactPair
    from .constitutive._j2_batch import supports_batch
    from .constitutive.small_strain_explicit import SmallStrainExplicitMaterial, _builtin_j2_law
    from .constraints import DirichletConstraint, TimeDependentDirichlet, constraint_assets
    from .loads import BoundaryLoad
    from .materials.properties import ElasticIsotropicProperties

    resident = provider.compute_backend == "resident"
    nonlinear = provider.name == "j2_small_strain_static"
    allowed = {"name", "progress"}
    if resident:
        allowed.update(("dt", "steps", "state", "execution_kernel", "contact_motion_limit",
                        "save_every", "history_every", "contact_pairs"))
    elif nonlinear:
        allowed.update(("incrementation", "quadrature_degree", "amplitude"))
    if (model.study.physics != "solid_mechanics" or model.study.dimension != 3
            or model.eigenstrains or len(model.materials) != 1 or model.materials[0].region is not None
            or request.option("progress") not in (None, False)
            or any(v is not None and k not in allowed for k, v in request.options.items())):
        return None
    law = model.materials[0].item
    if nonlinear:
        if not supports_batch(law):
            return None
        amplitude = request.option("amplitude")
        if amplitude is not None and not getattr(amplitude, "fingerprint", None):
            return None
        inputs = [law.as_dict(), getattr(amplitude, "fingerprint", None)]
    elif type(law) is ElasticIsotropicProperties:
        inputs = [float(law.young), float(law.poisson), float(law.density)]
    elif resident and type(law) is SmallStrainExplicitMaterial:
        j2 = _builtin_j2_law(law)
        if j2 is None:
            return None
        inputs = [j2.as_dict(), float(law.density)]
    else:
        return None

    pairs = request.option("contact_pairs")
    if pairs is not None and not isinstance(pairs, (list, tuple)):
        return None
    for pair in pairs or model.boundary_models:
        if not resident or type(pair) is not DeformableContactPair:
            return None
        inputs.append(pair.summary())
    for item in constraint_assets(model.constraints):
        if type(item) is DirichletConstraint:
            inputs.append(fingerprint(item.bc.dof_indices()[0], item.value.value))
        elif resident and type(item) is TimeDependentDirichlet and item.amplitude.fingerprint:
            inputs.append(fingerprint(item.bc.dof_indices()[0], item.amplitude.fingerprint))
        else:
            return None
    loads = []
    for load in model.loads:
        if type(load) is not BoundaryLoad:
            return None
        tags = load.location.facet_tags
        inputs.append(fingerprint(tags.indices, tags.values, load.measure.subdomain_id()))
        loads.append(fingerprint(getattr(load.value, "value", load.value)))
    family = None
    if loads and not (resident or nonlinear):
        from .mechanics._resident_inputs import mesh_identity
        space = getattr(request.target, "value", request.target).function_space
        family = _digest(["static", mesh_identity(space), str(space.ufl_element()), inputs])
    return _digest([base, inputs, loads]), family


def linear(problem):
    """Use existing operator identities for scalar, vector and mixed K/F systems."""
    import numpy as np
    from mpi4py import MPI
    from .mechanics._resident_inputs import mesh_identity
    from .operators.identity import _form_identity

    field = problem._solution()
    space = field.function_space
    domain = space.mesh
    if (MPI.COMM_WORLD.size != 1 or domain.comm.size != 1 or field.x.array.dtype != np.float64
            or problem.mpc_constraint is not None):
        return None
    missing = []
    lhs = _form_identity(problem.system.lhs_form(), domain=domain, path="K", missing=missing)
    rhs = _form_identity(problem.system.rhs_form(), domain=domain, path="F", missing=missing)
    if missing:
        return None
    values = np.zeros_like(field.x.array)
    supports = []
    for bc in problem.bcs:
        bc.set(values)
        supports.append(fingerprint(bc.dof_indices()[0]))
    family = _digest(["K/F", mesh_identity(space), lhs, supports, rhs["ufl_signature"]])
    return _digest([family, rhs, fingerprint(values)]), family


def fields(step, result, cuda, operation):
    if result.status != "completed":
        raise ValueError("Incomplete Step")
    if result.verification is not None:
        result.verification.require(result.verification.minimum_trust_level or "converged")
    if operation == "linear_system":
        _direct(step, cuda)
        return (step._solution().x.array,)
    if operation == "j2_newton":
        return _plasticity(step, cuda)
    resident = result.metadata.get("resident_execution")
    if resident:
        stats = resident["measurements"]
        if (resident["completed"] != step.steps or stats["rejected_windows"]
                or resident["executed_device"] != ("cuda" if cuda else "cpu")
                or (cuda and resident["requested"]["capture"] and not stats.get("graph_replays"))):
            raise ValueError("Incomplete resident execution")
        values = [result.field("Displacement").x.array, result.field("RF"), result.field("S"),
                  step.state.v.x.array, step.state.a.x.array]
        for name in sorted(result.fields):
            if name.startswith("STATE_") or name in ("COPEN", "CF", "CFT", "CSLIP_INC", "CFRIC_WORK"):
                values.append(result.field(name))
        return values
    _direct(step.problem, cuda)
    return (result.field("Displacement").x.array, result.quantity("reaction_force_resultant"),
            result.quantity("strain_energy"))


def _direct(problem, cuda):
    info = problem.last_solve_info.as_dict()
    if not info["converged"] or (info["kind"] == "nvidia_cudss_direct") != cuda:
        raise ValueError("Unexpected direct solver")


def _plasticity(step, cuda):
    from .backends._cudss import uses_cuda
    info = step.last_solve_info
    if (not info.completed_step or len(info.attempts) != len(info.increments)
            or uses_cuda(step.solver_options.linear_solver) != cuda
            or not any(i.iterations for i in info.increments)):
        raise ValueError("Unqualified plasticity path")
    q = step.state
    return (step.solution.x.array, step.reaction_field().x.array, q.stress.values,
            q.plastic_strain.values, q.equivalent_plastic_strain.values,
            [i.load_factor for i in info.increments], [i.iterations for i in info.increments],
            [[e.internal_energy, e.plastic_dissipation, e.isotropic_hardening_energy]
             for e in step.energy_history])
