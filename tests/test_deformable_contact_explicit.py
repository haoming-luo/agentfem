# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import numpy as np
import pytest
from dolfinx import fem

from agentfem import fracture, problems, state, time
from agentfem._deformable_q1_contact import DeformableQ1Penalty
from agentfem._interface_quadrilateral import BilinearReferenceTrace
from agentfem.constitutive._explicit_material_driver import ExplicitQuadratureResponse
from agentfem.elements._finite_uniform_hex_dolfinx import FiniteUniformHexResidual
from agentfem.mechanics._deformable_contact_explicit import DeformableQ1ContactResidual
from agentfem.mechanics._response_hex_explicit import (
    ResponseHexExplicitResidual,
    ResponseHexWorkMonitor,
)
from test_explicit_material_quadrature import ResponseOnly
from test_nonmatching_global import _blocks
from test_quadrilateral_global import _trace


def test_disjoint_trace_force_scatter_is_exact_on_unsorted_maps():
    from types import SimpleNamespace

    rng = np.random.default_rng(42)
    mapping = rng.permutation(503)
    pair = SimpleNamespace(secondary_dofs=mapping[:111], primary_dofs=mapping[124:433])
    response = SimpleNamespace(secondary_residual=rng.normal(size=(111, 3)),
                               primary_residual=rng.normal(size=(309, 3)))
    vector = SimpleNamespace(array=rng.normal(size=503*3))
    expected = vector.array.reshape(-1, 3).copy()
    expected[pair.secondary_dofs] += response.secondary_residual
    expected[pair.primary_dofs] += response.primary_residual
    DeformableQ1ContactResidual._add(pair, vector, response)
    assert vector.array.tobytes() == expected.tobytes()


def make_step(dt=1e-4, steps=20, *, closed=False, separated=False, exclude_first=False,
              execution=None):
    domain = _blocks(1, 2, cell_type="hexahedron")
    # A smaller lower block puts its contact nodes strictly inside the upper
    # surface. Coincident boundary edges need the separate normal-cone gate.
    cells = domain.geometry.dofmaps[0]
    lower = np.unique(cells[domain.geometry.x[cells, 2].mean(axis=1) < 0])
    domain.geometry.x[lower, :2] = 0.25 + 0.5 * domain.geometry.x[lower, :2]
    u = fem.Function(fem.functionspace(domain, ("Lagrange", 1, (3,))))
    history = state.second_order_state(u)
    law = ResponseOnly()
    response = ExplicitQuadratureResponse.create(domain, law.state_schema)
    internal = FiniteUniformHexResidual(
        history.u.value,
        response,
        density=1.0,
        hourglass_modulus=1.0,
        hourglass_scale=0.1,
    )
    body = ResponseHexExplicitResidual(
        internal,
        law,
        time_increment_ceiling=1e-3,
        stress_free_initial_state=True,
        material_identity={"test": "response_only"},
    )
    a, na = _trace(u.function_space, False)
    b, nb = _trace(u.function_space, True)
    a = BilinearReferenceTrace(a.vertices, a.quadrilaterals, tolerance=1e-10)
    b = BilinearReferenceTrace(b.vertices, b.quadrilaterals, tolerance=1e-10)
    if closed:
        xyz = u.function_space.tabulate_dof_coordinates()
        cells = internal.cell_nodes[xyz[internal.cell_nodes, 2].mean(axis=1) > 0]
        faces = cells[
            :,
            [
                [0, 2, 3, 1],
                [4, 5, 7, 6],
                [0, 1, 5, 4],
                [1, 3, 7, 5],
                [3, 2, 6, 7],
                [2, 0, 4, 6],
            ],
        ].reshape(-1, 4)
        _, first, count = np.unique(
            np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
        )
        faces = faces[first[count == 1]]
        nb, inverse = np.unique(faces, return_inverse=True)
        b = BilinearReferenceTrace(xyz[nb], inverse.reshape(-1, 4), tolerance=1e-10)
    candidates = np.ones(len(a.vertices), dtype=bool)
    if exclude_first:
        candidates[0] = False
    operator = DeformableQ1Penalty(
        a,
        b,
        candidate_nodes=candidates,
        penalty=100.0,
        search_radius=0.5,
        geometry_policy="reviewed_closed_solid" if closed else "oriented_open_patch",
        execution=execution,
    )
    residual = DeformableQ1ContactResidual(
        body,
        operator=operator,
        displacement=history.u.value,
        secondary_dofs=na,
        primary_dofs=nb,
        time_increment_ceiling=1e-3,
    )
    xyz = u.function_space.tabulate_dof_coordinates()
    for nodes in internal.cell_nodes:
        history.v.value.x.array.reshape(-1, 3)[nodes, 2] = -0.1 * np.sign(
            xyz[nodes, 2].mean()
        )
    if separated:
        history.v.value.x.array[:] *= -1
    ledger = fracture.DynamicEnergyLedger(
        energy=ResponseHexWorkMonitor(body),
        state=history,
        mass=internal,
        residual=residual,
    )
    step = problems.explicit_dynamics(
        state=history,
        integrator=time.explicit.central_difference(state=history, mass=internal),
        residual=residual,
        dt=dt,
        steps=steps,
        history_monitor=ledger,
        history_every=1,
        progress=False,
    )
    return step


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("reuse", ["incremental", "anchored"])
def test_actual_two_body_contact_restart_and_momentum(tmp_path, closed, reuse):
    from agentfem.boundary_models import Q1ContactExecution
    execution = Q1ContactExecution({'test': 'restart'}, separation_reuse=reuse)
    continuous = make_step(closed=closed, execution=execution)
    mass = continuous.residual.base.internal.mass_diagonal.reshape(-1, 3)
    initial_momentum = np.sum(
        mass * continuous.state.v.value.x.array.reshape(-1, 3), axis=0
    )
    continuous.run()
    partial = make_step(closed=closed, execution=execution)
    partial.run(until_step=8)
    path = partial.save_checkpoint(tmp_path / "deformable")
    resumed = make_step(closed=closed, execution=execution)
    resumed.load_checkpoint(path)
    resumed.run()
    for name in ("u", "v", "a"):
        np.testing.assert_array_equal(
            getattr(resumed.state, name).value.x.array,
            getattr(continuous.state, name).value.x.array,
        )
    assert resumed.history_records == continuous.history_records
    assert resumed.residual.snapshot() == continuous.residual.snapshot()
    assert continuous.residual.accepted[2].potential_energy > 0
    mass = continuous.residual.base.internal.mass_diagonal.reshape(-1, 3)
    momentum = np.sum(mass * continuous.state.v.value.x.array.reshape(-1, 3), axis=0)
    np.testing.assert_allclose(momentum, initial_momentum, atol=1e-14)


@pytest.mark.parametrize("first,second", [("two_rays", "interior_normal"),
                                          ("interior_normal", "two_rays")])
def test_core_sign_policy_restart_matches_continuous_path(tmp_path, first, second):
    from agentfem.boundary_models import Q1ContactExecution

    def build(sign):
        return make_step(closed=True, execution=Q1ContactExecution(
            {"test": "sign-policy"}, sign_policy=sign))

    continuous = build(first)
    continuous.run()
    partial = build(first)
    partial.run(until_step=8)
    path = partial.save_checkpoint(tmp_path / "sign-policy")
    resumed = build(second)
    assert partial.residual.identity == resumed.residual.identity
    assert partial.residual.operator.summary() != resumed.residual.operator.summary()
    resumed.load_checkpoint(path)
    resumed.run()
    for name in ("u", "v", "a"):
        np.testing.assert_array_equal(getattr(resumed.state, name).value.x.array,
                                      getattr(continuous.state, name).value.x.array)
    assert resumed.history_records == continuous.history_records
    assert resumed.residual.snapshot() == continuous.residual.snapshot()
    assert resumed.residual.accepted[2].potential_energy > 0
    changed = make_step(closed=True, execution=Q1ContactExecution(
        {"test": "different-provider"}, sign_policy=second))
    with pytest.raises(ValueError, match="identity"):
        changed.load_checkpoint(path)


def test_changed_contact_coverage_cannot_resume_old_checkpoint(tmp_path):
    old = make_step(closed=True, exclude_first=True)
    old.run(until_step=2)
    path = old.save_checkpoint(tmp_path / "excluded")
    expanded = make_step(closed=True)
    before = [getattr(expanded.state, name).value.x.array.copy()
              for name in ("u", "v", "a")]
    with pytest.raises(ValueError):
        expanded.load_checkpoint(path)
    for name, expected in zip(("u", "v", "a"), before, strict=True):
        np.testing.assert_array_equal(getattr(expanded.state, name).value.x.array, expected)
    assert expanded.completed_steps == 0


def test_deformable_contact_outer_commit_failure_rolls_back(monkeypatch):
    step = make_step()
    step.run(until_step=2)
    before = step.residual.snapshot()
    displacement = step.state.u.value.x.array.copy()
    original = step.residual.commit

    def fail():
        original()
        raise RuntimeError("injected after contact commit")

    monkeypatch.setattr(step.residual, "commit", fail)
    with pytest.raises(RuntimeError, match="injected"):
        step.run(until_step=3)
    assert step.residual.snapshot() == before
    np.testing.assert_array_equal(step.state.u.value.x.array, displacement)


def test_corrupt_contact_restore_does_not_touch_body():
    step = make_step()
    step.run(until_step=2)
    before = step.residual.snapshot()
    corrupt = deepcopy(before)
    corrupt["accepted"][0][0][0] = np.nan
    corrupt["base"]["gradient"][0][0][0] = 2
    with pytest.raises(ValueError, match="finite real"):
        step.residual.restore(corrupt)
    assert step.residual.snapshot() == before


@pytest.mark.parametrize('overlap', [False, True])
def test_geometry_service_failure_preserves_whole_accepted_increment(monkeypatch, overlap):
    from contextlib import nullcontext

    step = make_step(steps=3, closed=True)
    step.run(until_step=2)
    before = step.residual.snapshot()
    fields = {name: getattr(step.state, name).value.x.array.copy() for name in ('u', 'v', 'a')}
    history = deepcopy(step.history_records)
    original = step.residual._evaluate_contact

    def failed_service(values):
        raise TimeoutError('Q1 geometry worker batch timed out')

    monkeypatch.setattr(step.residual, '_evaluate_contact', failed_service)
    context = step.residual.overlap_execution() if overlap else nullcontext()
    with context, pytest.raises(TimeoutError, match='timed out'):
        step.run(until_step=3)
    assert step.residual.snapshot() == before
    assert step.history_records == history
    for name, value in fields.items():
        np.testing.assert_array_equal(getattr(step.state, name).value.x.array, value)

    monkeypatch.setattr(step.residual, '_evaluate_contact', original)
    step.run()
    reference = make_step(steps=3, closed=True)
    reference.run()
    assert step.residual.snapshot() == reference.residual.snapshot()
    assert step.history_records == reference.history_records


def test_two_body_energy_time_refinement():
    errors = []
    for dt, steps in ((1e-3, 20), (5e-4, 40), (2.5e-4, 80)):
        step = make_step(dt=dt, steps=steps)
        step.run()
        last = step.history_records[-1]
        errors.append(abs(last["energy_balance_error"]))
    assert errors[1] < 0.35 * errors[0]
    assert errors[2] < 0.35 * errors[1]


@pytest.mark.parametrize('reuse', ['incremental', 'anchored'])
def test_outside_to_outside_tunneling_is_rejected_before_material_update(reuse):
    from agentfem.boundary_models import Q1ContactExecution
    step = make_step(steps=1, closed=True, execution=Q1ContactExecution(
        {'test': 'tunneling'}, separation_reuse=reuse))
    residual = step.residual
    values = step.state.u.value.x.array.reshape(-1, 3)
    # Contact-only swept-path test: start .1 below the primary solid and end
    # .2 above it. Both endpoint penalty forces vanish, but the path crosses.
    values[residual.secondary_dofs, 2] = -0.1
    residual.initialize_accepted_state()
    accepted = residual.accepted
    before_material = (
        residual.base.internal.response.state.committed_state_vectors().copy()
    )
    values[residual.secondary_dofs, 2] = 1.2
    with pytest.raises(ValueError, match="Potential missed contact crossing"):
        residual.assemble_vector()
    assert residual.trial is None and residual.accepted is accepted
    np.testing.assert_array_equal(
        residual.base.internal.response.state.committed_state_vectors(), before_material
    )


def test_contact_path_reuses_motion_only_within_one_evaluation(monkeypatch):
    step = make_step(closed=True)
    residual = step.residual
    live = step.state.u.value.x.array.reshape(-1, 3)
    live[residual.secondary_dofs, 2] = -0.1
    residual.initialize_accepted_state()
    original = residual._path_motion
    motions = []

    def measured(values):
        motion = original(values)
        motions.append(motion)
        return motion

    monkeypatch.setattr(residual, "_path_motion", measured)
    values = residual._values()
    assert not any(np.shares_memory(live, v) for v in values)
    values[0][:, 2] += .01
    assert residual._evaluate_contact(values).projection is None
    values[0][:, 2] += .1
    assert residual._evaluate_contact(values).potential_energy > 0
    assert len(motions) == 2 and motions[0] is not motions[1]
    assert residual.trial is None


def test_proved_separation_skips_search_without_fabricating_projection(monkeypatch):
    step = make_step(closed=True)
    residual = step.residual
    step.state.u.value.x.array.reshape(-1, 3)[residual.secondary_dofs, 2] = -0.1
    residual.initialize_accepted_state()
    search = residual.operator.evaluate
    calls = []

    def counted(*values):
        calls.append(1)
        return search(*values)

    monkeypatch.setattr(residual.operator, "evaluate", counted)
    values = tuple(a.copy() for a in residual.accepted[:2])
    values[0][:, 2] += 0.01
    bounded = residual._evaluate_current(values)
    assert calls == [] and bounded.projection is None
    assert bounded.potential_energy == 0
    assert np.all(bounded.separation_lower_bounds > 0)
    exact = search(*values)
    assert np.all(bounded.separation_lower_bounds <= exact.projection.signed_gaps)
    np.testing.assert_array_equal(bounded.secondary_residual, exact.secondary_residual)
    # Approaching through the old separation invalidates the bound; exact
    # search discovers penetration and supplies a real projection again.
    values[0][:, 2] += 0.1
    active = residual._evaluate_current(values)
    assert calls == [1] and active.projection is not None
    assert active.potential_energy > 0


def test_anchor_avoids_oscillatory_reclassification_but_retains_active_projection(monkeypatch):
    from agentfem.boundary_models import Q1ContactExecution
    step = make_step(closed=True, execution=Q1ContactExecution(
        {'test': 'anchor'}, separation_reuse='anchored'))
    residual = step.residual
    step.state.u.value.x.array.reshape(-1, 3)[residual.secondary_dofs, 2] = -.1
    residual.initialize_accepted_state()
    search = residual.operator.evaluate
    calls = []
    def counted(*values, **options):
        calls.append(1)
        return search(*values, **options)
    monkeypatch.setattr(residual.operator, 'evaluate', counted)
    reference = tuple(a.copy() for a in residual.accepted[:2])
    for index in range(30):
        values = tuple(a.copy() for a in reference)
        values[0][:, 2] += .01 if index % 2 else -.01
        response = residual._evaluate_contact(values)
        assert response.projection is None and response.potential_energy == 0
        assert np.all(response.gap_lower_bounds > 0)
        # Geometry-only sequence, not a simulated material/time increment.
        residual.accepted = (*values, response)
    assert calls == []
    assert residual._separation_anchor is not None
    values = tuple(a.copy() for a in reference)
    values[0][:, 2] += .11
    active = residual._evaluate_contact(values)
    assert calls == [1] and active.potential_energy > 0
    exact = search(*values)
    np.testing.assert_array_equal(active.secondary_residual, exact.secondary_residual)
    np.testing.assert_array_equal(active.primary_residual, exact.primary_residual)
    residual.rollback()
    assert residual._separation_anchor is None


def test_anchor_bounds_remain_below_fresh_deforming_surface_distance():
    from agentfem.boundary_models import Q1ContactExecution
    step = make_step(closed=True, execution=Q1ContactExecution(
        {'test': 'deforming-anchor'}, separation_reuse='anchored'))
    residual = step.residual
    step.state.u.value.x.array.reshape(-1, 3)[residual.secondary_dofs, 2] = -.1
    residual.initialize_accepted_state()
    anchor = tuple(a.copy() for a in residual.accepted[:2])
    rng = np.random.default_rng(291)
    for _ in range(5):
        values = tuple(a + rng.uniform(-.003, .003, a.shape) for a in anchor)
        bounded = residual._evaluate_contact(values)
        exact = residual.operator.evaluate(*values)
        assert bounded.projection is None
        assert np.all(bounded.gap_lower_bounds <= exact.path_gaps)
        np.testing.assert_array_equal(bounded.secondary_residual, exact.secondary_residual)
        residual.accepted = (*values, bounded)


def test_partial_separation_lifecycle_uses_fresh_contact_for_expired_bounds(monkeypatch):
    step = make_step(closed=True)
    residual = step.residual
    step.state.u.value.x.array.reshape(-1, 3)[residual.secondary_dofs, 2] = -.1
    residual.initialize_accepted_state()
    values = tuple(a.copy() for a in residual.accepted[:2])
    values[0][:2, 2] += .11
    values[0][2:, 2] += .01
    mixed = residual._evaluate_current(values)
    exact = residual.operator.evaluate(*values)
    assert mixed.projection_indices is not None
    np.testing.assert_array_equal(mixed.projection_indices, [0, 1])
    np.testing.assert_allclose(mixed.secondary_residual, exact.secondary_residual)
    np.testing.assert_allclose(mixed.primary_residual, exact.primary_residual)
    assert mixed.potential_energy == pytest.approx(exact.potential_energy)
    # Search optimization must not modify the accepted transaction.
    np.testing.assert_array_equal(residual.accepted[0][:, 2], -.1)
    assert residual.trial is None
    # A policy wrapper around evaluation must still see active responses.
    original = residual.operator.evaluate
    def separation_only(*args, **options):
        answer = original(*args, **options)
        if answer.potential_energy > 0:
            raise ValueError("policy refuses active contact")
        return answer
    monkeypatch.setattr(residual.operator, "evaluate", separation_only)
    with pytest.raises(ValueError, match="policy refuses"):
        residual._evaluate_current(values)


def test_frozen_contact_rows_bound_independent_mass_scaled_normal_operator():
    step = make_step(closed=True)
    residual = step.residual
    step.state.u.value.x.array.reshape(-1, 3)[residual.secondary_dofs, 2] = .02
    residual.initialize_accepted_state()
    response = residual.accepted[2]
    assert np.any(response.projection.signed_gaps < 0)
    mass = np.linspace(1., 2., step.state.u.value.x.array.size).reshape(-1, 3)
    rows = residual.frozen_projection_row_sums(mass)
    dense = np.zeros((mass.size, mass.size))
    for point, gap in enumerate(response.projection.signed_gaps):
        if gap >= 0:
            continue
        normal = response.projection.normals[point]
        gradient = np.zeros_like(mass)
        gradient[residual.secondary_dofs[residual.operator.nodes[point]]] += normal
        np.add.at(gradient, residual.primary_dofs[response.primary_nodes[point]],
                  -response.primary_weights[point, :, None] * normal)
        scaled = (gradient / np.sqrt(mass)).ravel()
        dense += residual.operator.law.penalty * residual.operator.weights[point] * np.outer(scaled, scaled)
    assert np.linalg.eigvalsh(dense)[-1] <= rows.max() * (1 + 1e-13)
    assert rows.max() > 0
    with pytest.raises(ValueError, match="inertia"):
        residual.frozen_projection_row_sums(mass.ravel())
    residual.trial = residual.accepted
    with pytest.raises(RuntimeError, match="accepted"):
        residual.frozen_projection_row_sums(mass)


def test_frozen_contact_rows_are_zero_for_separated_state():
    step = make_step(closed=True)
    residual = step.residual
    step.state.u.value.x.array.reshape(-1, 3)[residual.secondary_dofs, 2] = -.1
    residual.initialize_accepted_state()
    mass = np.ones_like(step.state.u.value.x.array).reshape(-1, 3)
    np.testing.assert_array_equal(residual.frozen_projection_row_sums(mass), 0)


def test_bound_only_response_rejects_forces_or_false_separation():
    from agentfem._deformable_q1_contact import DeformableContactResponse

    with pytest.raises(ValueError, match="force-free"):
        DeformableContactResponse(
            np.ones((1, 3)), np.zeros((1, 3)), 0.0, None, None, None, np.array([0.1])
        )


def test_separated_contact_restart_preserves_physics(tmp_path):
    def separated():
        return make_step(steps=5, closed=True, separated=True)

    continuous = separated()
    continuous.run()
    partial = separated()
    partial.run(until_step=3)
    assert partial.residual.accepted[2].projection is None
    path = partial.save_checkpoint(tmp_path / "separated")
    resumed = separated()
    resumed.load_checkpoint(path)
    resumed.run()
    for name in ("u", "v", "a"):
        np.testing.assert_array_equal(
            getattr(resumed.state, name).value.x.array,
            getattr(continuous.state, name).value.x.array,
        )
    assert resumed.history_records == continuous.history_records


def test_identical_contact_geometry_reuses_search_but_not_material_update(monkeypatch):
    step = make_step(steps=3, closed=True)
    step.state.v.value.x.array[:] = 0
    calls = {"search": 0, "material": 0}
    search = step.residual.operator.evaluate
    material = step.residual.base.assemble_vector

    def counted_search(*args):
        calls["search"] += 1
        return search(*args)

    def counted_material():
        calls["material"] += 1
        return material()

    monkeypatch.setattr(step.residual.operator, "evaluate", counted_search)
    monkeypatch.setattr(step.residual.base, "assemble_vector", counted_material)
    step.run()
    assert calls == {"search": 1, "material": 3}


def test_geometry_evaluation_does_not_assemble_or_commit_body(monkeypatch):
    step = make_step(steps=3, closed=True)
    step.run(until_step=1)
    residual = step.residual
    before = residual.snapshot()
    values = residual._values()
    for value in values:
        value.flags.writeable = False

    def forbidden():
        raise AssertionError("Geometry evaluation accessed the body or PETSc field")

    monkeypatch.setattr(residual.base, "assemble_vector", forbidden)
    monkeypatch.setattr(residual, "_values", forbidden)
    response = residual._evaluate_contact(values)
    assert response is residual.accepted[2]
    assert residual.trial is None
    assert residual.snapshot() == before
