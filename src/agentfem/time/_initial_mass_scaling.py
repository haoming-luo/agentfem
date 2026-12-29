# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference-operator mass preparation, not a nonlinear stability estimator.

Reuse element/penalty geometry and the common planner. No material is called,
no search projection is selected, and no trial/accepted State is mutated.
"""
import numpy as np

from ._nodal_inertia import plan_nodal_inertia, diagnose_nodal_increment
from ._scaled_inertia import FixedScaledInertia


def describe_increment_limits(report, active, material_summary, policy_id):
    """Annotate estimates only. Never call a provider or infer a missing limit."""
    from collections.abc import Mapping

    limits = dict(active)
    identity = material_summary.get("identity")
    if (policy_id is not None and isinstance(identity, Mapping)
            and identity.get("kind") == "strain_history_runtime"
            and isinstance(identity.get("spec"), Mapping)):
        value = identity["spec"].get("increment_ceiling")
        if type(value) in (float, int) and 0 < value < float("inf"):
            limits["material"] = value
    report["declared_increment_ceilings"] = limits
    report["material_increment_check_at_runtime"] = policy_id is not None
    numeric = report["increment_diagnostics"].get("numerical_mass", {})
    for row in numeric.get("regional_screen", {}).get("candidates", ()):
        # A contact-only ceiling is not a ceiling for contact-free interiors.
        row["exceeds_shared_ceilings"] = [
            name for name in ("step", "body", "material")
            if name in limits and row["target_increment"] > limits[name]
        ]
    for row in report["increment_diagnostics"]["physical_mass"]["initial_mass_costs"]:
        row["exceeds_declared_ceilings"] = [
            name for name, cap in limits.items() if row["target_increment"] > cap
        ]


def _deformable_reference_rows(pair, count):
    """Enclose any frozen interpolation in the initial search neighborhood.

    For point p and nonnegative Q1 weights a with sum(a)=1,
    ||v_p-sum(a_j*v_j)||² <= 2||v_p||² + 2sum(a_j||v_j||²).
    Assign 2*k*w to p and each vertex of every candidate patch. Duplicate
    vertices across patches are counted once per point. Broad-phase false
    positives only increase this reference bound. This is NOT the derivative
    of a moving projection and says nothing about future contact neighborhoods.
    """
    from .._q1_surface_search import Q1SurfaceSearch
    selected = np.flatnonzero(pair.candidate_nodes)
    primary = pair.primary
    search = Q1SurfaceSearch(primary.vertices[primary.quadrilaterals],
                             node_ids=primary.quadrilaterals)
    rows = np.zeros((count, 3))
    points_with_candidates = 0
    max_candidates = 0
    penalty = float(pair.penalty)
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError('Initial contact planning requires positive finite penalty')
    scale = max(1., float(np.max(np.abs(primary.vertices))),
                float(np.max(np.abs(pair.secondary.vertices))))
    radius = pair.search_radius + search.padding + 128*np.finfo(float).eps*scale
    for point_id in selected:
        point = pair.secondary.vertices[point_id]
        facets = np.unique(search.tree.overlapping_facets(point-radius, point+radius) // 2)
        max_candidates = max(max_candidates, len(facets))
        if not len(facets):
            continue
        points_with_candidates += 1
        primary_ids = pair.primary_dofs[np.unique(primary.quadrilaterals[facets])]
        contribution = 2*penalty*pair.secondary.nodal_measures[point_id]
        rows[pair.secondary_dofs[point_id]] += contribution
        rows[primary_ids] += contribution
    if not np.isfinite(rows).all():
        raise ValueError('Deformable reference stiffness overflowed')
    return rows, {'candidate_points': len(selected),
                  'points_with_initial_neighborhood': points_with_candidates,
                  'maximum_candidate_facets': max_candidates,
                  'scope': 'frozen_Q1_interpolation_initial_search_neighborhood',
                  'moving_projection_geometric_tangent_included': False}


def _trace_body_rows(diagnostics, cell_nodes, cell_rows, coordinates, input_indices):
    """Attribute assembled body rows only. A penalty belongs to its own operator."""
    controllers = [item for report in diagnostics.values() for item in report["controllers"]]
    # One connectivity scan for both physical and numerical rankings. Do not
    # build an inverse mesh or retain per-cell data in a checkpoint.
    selected = np.zeros(len(coordinates), dtype=bool)
    for item in controllers:
        selected[item["node_index"]] = True
    cells, local = np.nonzero(selected[cell_nodes])
    owners = cell_nodes[cells, local]
    for item in controllers:
        node = item["node_index"]
        item["reference_coordinates"] = coordinates[node].tolist()
        hits = owners == node
        ids = cells[hits]
        rows = cell_rows[ids, local[hits]]
        total = float(rows.sum())
        order = np.lexsort((input_indices[ids], -rows))[:3]
        item["incident_cell_count"] = len(ids)
        item["leading_body_cells"] = [
            {"input_cell_index": int(input_indices[ids[i]]),
             "center": coordinates[cell_nodes[ids[i]]].mean(axis=0).tolist(),
             "body_row_fraction": float(rows[i]/total)}
            for i in order if rows[i] > 0
        ]


def lower_initial_mass_scaling(policy, internal, history, *, dt, cohesive,
                              rigid_adapters, deformable, viscosity):
    from .._penalty_stability import penalty_stencil_row_sums
    from ..elements._bulk_viscosity import bulk_viscosity_response
    if dt > policy.target_increment:
        raise ValueError('Step dt must not exceed the mass-scaling target increment')
    if np.any(history.u.value.x.array) or np.any(history.v.value.x.array):
        raise ValueError('Initial mass planning requires zero displacement and velocity')
    nodes = internal.cell_nodes
    physical = internal.mass_diagonal.reshape(-1, 3)[:, 0]
    count = len(physical)

    def assemble(values):
        if values.shape == nodes.shape:
            return np.repeat(np.bincount(nodes.ravel(), weights=values.ravel(),
                                          minlength=count)[:, None], 3, axis=1)
        return np.column_stack([np.bincount(nodes.ravel(), weights=values[:, :, j].ravel(),
                                           minlength=count) for j in range(3)])

    body_rows = internal.cells.tangent_envelope_cell_row_majorant(
        positive_modulus=policy.reference_modulus)
    contributions = {'body_hourglass': assemble(body_rows)}
    # Protect declared traces, not just initially loaded rows: a new patch
    # can enter contact as the surface moves.
    protected = np.zeros(count, dtype=bool)
    details = {}
    unit_mass = np.ones((count, 3))  # request unscaled stiffness, not M^-1/2 K M^-1/2
    if cohesive is not None:
        from .._elastic_cohesive import ElasticCohesiveLaw
        law = cohesive.assembler.law
        if not isinstance(law, ElasticCohesiveLaw) or not (
            law.normal_stiffness == law.tangential_stiffness == law.second_tangential_stiffness
        ):
            raise NotImplementedError('Initial finite bond planning requires isotropic elasticity')
        pairing = cohesive.assembler.pairing
        protected[cohesive.negative_dofs] = True
        protected[cohesive.positive_dofs] = True
        contributions['cohesive'] = penalty_stencil_row_sums(
            np.concatenate((cohesive.negative_dofs[pairing.negative_nodes],
                            cohesive.positive_dofs[pairing.positive_nodes]), axis=1),
            np.concatenate((-pairing.negative_weights, pairing.positive_weights), axis=1),
            pairing.weights, law.normal_stiffness, unit_mass)
    for pair, adapter in rigid_adapters:
        trace = adapter.trace
        protected[trace.node_ids] = True
        contributions[f'rigid_contact:{pair.name}'] = penalty_stencil_row_sums(
            trace.node_ids, trace.shape_values, trace.weights, pair.law.penalty, unit_mass)
    for pair in deformable:
        protected[pair.secondary_dofs] = True
        protected[pair.primary_dofs] = True
        name = f'deformable_contact:{pair.name}'
        contributions[name], details[name] = _deformable_reference_rows(pair, count)
    damping = {}
    if viscosity is not None:
        zero = np.zeros((len(nodes), 8, 3))
        response = bulk_viscosity_response(internal.cells, zero, zero,
            include_row_majorant=True, **viscosity.options(np.ones(len(nodes))))
        damping['initial_bulk_viscosity'] = assemble(response.damping_row_majorant)
    plan = plan_nodal_inertia(physical, stiffness_rows=contributions, damping_rows=damping,
        target_increment=policy.target_increment, safety_factor=policy.safety_factor)
    mass = FixedScaledInertia(internal.mass_diagonal, factor=plan.nodal_factors)
    ratio = mass.summary()['added_mass_ratio']
    if ratio > policy.maximum_added_mass_ratio:
        raise ValueError(
            f"AFM-MASS-BUDGET: target_increment={policy.target_increment:g} requires "
            f"added_mass_ratio={ratio:.8g} across {plan.summary()['nodes_scaled']} nodes; "
            f"exceeds its added-mass budget of {policy.maximum_added_mass_ratio:g}. "
            "Review the target increment and Step dt together; mass was not applied.")
    diagnostics = {}
    coordinates = history.u.value.function_space.tabulate_dof_coordinates()
    for name, nodal_mass in (('physical_mass', physical),
                             ('numerical_mass', plan.numerical_nodal_mass)):
        diagnostic = diagnose_nodal_increment(
            nodal_mass, stiffness_rows=contributions, damping_rows=damping,
            requested_increment=dt, safety_factor=policy.safety_factor,
            initial_policy=policy if name == 'physical_mass' else None,
            _regions=(nodes, protected) if name == 'numerical_mass' else None)
        diagnostic['node_identity_scope'] = 'current_serial_displacement_node_order'
        diagnostics[name] = diagnostic
    _trace_body_rows(diagnostics, nodes, body_rows, coordinates,
                     history.u.value.function_space.mesh.topology.original_cell_index)
    report = {**policy.summary(), 'plan': plan.summary(), 'operator_details': details,
              'increment_diagnostics': diagnostics,
              'maximum_unscaled_stiffness_rows': {key: float(row.max(initial=0))
                                                 for key, row in contributions.items()},
              'generated_from_current_mesh': True,
              'nonlinear_material_tangent_included': False,
              'curved_contact_negative_curvature_certified': False,
              'quadratic_viscosity_at_zero_velocity': 0.}
    return mass, report
