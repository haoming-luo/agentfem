# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import json
import numpy as np
import pytest
import ufl
from mpi4py import MPI
from agentfem import constitutive, fields, loads, mesh, models, results, studies


def model():
    d = mesh.rectangle((0., 0.), (2., 1.), (4, 2), comm=MPI.COMM_WORLD)
    m = models.create(study=studies.static_solid(dimension=2, assumption='plane_stress'), mesh=d)
    u = m.field(fields.displacement(d, degree=1))
    m.material(constitutive.isotropic_elastic(young=1000., poisson=.3, density=1.))
    left = mesh.boundary(d, lambda x: np.isclose(x[0], 0), name='left', tag=1)
    right = mesh.boundary(d, lambda x: np.isclose(x[0], 2), name='right', tag=2)
    m.clamp(u, on=left)
    return d,m,u,right


def test_expression_tuple_matches_explicit_vector_and_resultant():
    d,m,u,right = model()
    x = ufl.SpatialCoordinate(d)
    a = loads.traction((1 + .8*ufl.cos(2*np.pi*x[1]), 0.), on=right)
    b = loads.traction(ufl.as_vector((1 + .8*ufl.cos(2*np.pi*x[1]), 0.)), on=right)
    np.testing.assert_allclose(results.boundary_resultant(a.value, on=right), results.boundary_resultant(b.value, on=right))
    m.load(a)
    before = u.value.x.array.copy()
    card = m.review(target=u)
    json.dumps(card, allow_nan=False)
    assert card['capability']['supported']
    assert card['solver_executed'] is False
    assert card['loads'][0]['reference_measure'] == pytest.approx(1.)
    assert card['constraints'][0]['owned_scalar_dof_count'] > 0
    assert card['rigid_modes']['remaining_modes'] == 0
    grid = card['discretization']
    assert grid['global_cells'] == 8
    assert grid['registered_scalar_dofs'] == 30
    assert grid['fields'][0]['degree'] == 1
    assert grid['fields'][0]['value_shape'] == [2]
    assert grid['bounds'] == [[0., 0.], [2., 1.]]
    assert card['loads'][0]['region']['global_owned_entities'] == 2
    assert card['constraints'][0]['regions'][0]['global_owned_entities'] == 2
    assert card['material_regions'][0]['region']['status'] == 'whole_domain'
    np.testing.assert_array_equal(before, u.value.x.array)


def test_load_errors_are_addressable():
    d,_,_,right = model()
    # Keep enough cells for every rank when this contract is checked under MPI.
    other = mesh.rectangle((0., 0.), (1., 1.), (2, 2), comm=MPI.COMM_WORLD)
    with pytest.raises(ValueError, match='AFM-LOAD-DOMAIN'):
        loads.traction((ufl.SpatialCoordinate(other)[0], 0), on=right)
    with pytest.raises(ValueError, match='AFM-LOAD-SHAPE'):
        loads.traction((1, 2, 3), on=right)
    with pytest.raises(ValueError, match='AFM-LOAD-FINITE'):
        loads.traction((float('nan'), 0), on=right)


def test_pressure_semantics_are_shared_with_discovery():
    from agentfem._api_discovery import callable_record
    d,_,u,right = model()
    for mode in ('reference', 'current'):
        pressure = loads.pressure(1, on=right, configuration=mode, displacement=u)
        assert pressure.summary()['physical_semantics'] == callable_record('loads.pressure')['physical_semantics'][mode]
    assert callable_record('models.Model.traction')['physical_semantics']['direction'] == 'supplied vector components'


def test_review_reports_unconstrained_model_and_empty_load():
    d,m,u,_ = model()
    m.constraints.clear()
    empty = mesh.boundary(d, lambda x: x[0] > 10, name='empty', tag=3)
    m.traction((1, 0), on=empty)
    card = m.review(target=u)
    assert card['rigid_modes']['remaining_modes'] == 3
    assert card['findings'][0]['code'] == 'AFM-REVIEW-EMPTY-LOAD'
    assert card['loads'][0]['region']['bounds'] is None


def test_quadratic_discretization():
    d,m,_,_ = model()
    m.fields.clear()
    u = m.field(fields.displacement(d, degree=2))
    m.constraints.clear()
    card = m.review(target=u)
    assert card['discretization']['registered_scalar_dofs'] == 90
    assert card['discretization']['fields'][0]['degree'] == 2
    assert card['discretization']['global_cells'] == 8


def test_independent_unknowns_sharing_a_space_are_not_aliases():
    from dolfinx import fem
    from agentfem._model_review import discretization
    d,m,_,_ = model()
    m.fields.clear()
    V = fem.functionspace(d, ('Lagrange', 1))
    a = m.field(fem.Function(V, name='A'))
    m.field(fem.Function(V, name='B'))
    m.field(a)
    card = discretization(m)
    assert card['registered_scalar_dofs'] == 30
    assert [f['shared_unknown'] for f in card['fields']] == [False, False, True]


def test_review_reuses_regions_once_and_does_not_keep_stale_geometry(monkeypatch):
    from dataclasses import replace
    d,m,u,right = model()
    m.traction((2.,0.), on=right)
    # Exercise one repeated region without assuming Python aliasing matches
    # on every MPI rank.
    from agentfem.constraints import dirichlet_constraints
    left = dirichlet_constraints(m.constraints)[0].location
    location = replace(left) if MPI.COMM_WORLD.rank == 0 else left
    m.fix(u, on=location, component=0, name='additional_x')
    from agentfem import _model_review
    original = _model_review.region_evidence
    calls = []
    def tracked(region, **kwargs):
        calls.append(region.name)
        return original(region, **kwargs)
    monkeypatch.setattr(_model_review, 'region_evidence', tracked)
    first = m.review(target=u)
    assert calls.count('right') == 1
    assert calls.count('left') == 2  # one rank uses a separate object
    first['constraints'][0]['regions'][0]['bounds'][0][0] = 99.
    assert first['constraints'][1]['regions'][0]['bounds'][0][0] == 0.
    d.geometry.x[:, 1] *= 2.
    second = m.review(target=u)
    assert second['loads'][0]['reference_measure'] == pytest.approx(2.)
    assert second['loads'][0]['region']['bounds'][1][1] == 2.


def test_review_region_sampling_failure_reaches_every_rank(monkeypatch):
    from dolfinx import mesh as dm
    d,m,u,_ = model()
    original = dm.entities_to_geometry
    def fail_on_one_rank(*args, **kwargs):
        if d.comm.rank == 0:
            raise ValueError('injected region sampling failure')
        return original(*args, **kwargs)
    monkeypatch.setattr(dm, 'entities_to_geometry', fail_on_one_rank)
    with pytest.raises((ValueError, RuntimeError), match='region sampling failure'):
        m.review(target=u)


def test_review_rejects_rank_inconsistent_constraint_plan():
    if MPI.COMM_WORLD.size < 2:
        pytest.skip('requires multiple ranks')
    _,m,u,_ = model()
    if MPI.COMM_WORLD.rank == 0:
        m.constraints.clear()
    with pytest.raises(RuntimeError, match='review communication plan.*differs across MPI ranks'):
        m.review(target=u)


def test_review_rejects_foreign_region_before_sampling():
    from dataclasses import replace
    _,m,u,_ = model()
    other = mesh.rectangle((0.,0.), (2.,1.), (4,2), comm=MPI.COMM_WORLD)
    if MPI.COMM_WORLD.rank == 0:
        m.regions[0] = replace(m.regions[0], domain=other)
    with pytest.raises((ValueError, RuntimeError), match='region must belong to the model mesh'):
        m.review(target=u)


def test_review_rejects_invalid_local_region_indices():
    from dataclasses import replace
    from types import SimpleNamespace
    from agentfem._model_review import region_evidence
    d,_,_,right = model()
    tags = right.facet_tags
    replacement = SimpleNamespace(dim=tags.dim, find=lambda _: np.array([-1], dtype=np.int32))
    region = replace(right, facet_tags=replacement) if d.comm.rank == 0 else right
    with pytest.raises((ValueError, RuntimeError), match='out-of-range entity indices'):
        region_evidence(region, study=studies.static_solid(dimension=2, assumption='plane_stress'))


def test_review_resolves_declared_contact_and_release_without_solving():
    from agentfem import boundary_models as bm, interactions
    _, m, u, right = model()
    wall = bm.rigid_body(bm.rigid_plane(point=(2., 0.), normal=(-1., 0.)))
    prop = interactions.ContactProperty(normal=bm.frictionless_penalty_contact_law(200.))
    m.add_boundary_model(prop.rigid_pair(right, wall, name="stop"))
    first = m.stage("press")
    m.stage("hold", previous=first)
    m.stage("release", inherit_model_boundaries=False)
    rows = m.review(target=u)["contact_stages"]
    json.dumps(rows, allow_nan=False)
    assert [row["stage"] for row in rows] == ["press", "hold", "release"]
    assert rows[0]["contacts"] == rows[1]["contacts"] == [m.boundary_models[0].summary()]
    assert rows[2]["contacts"] == []


def test_saved_preflight_does_not_run_case(tmp_path, capsys):
    from agentfem import cli, units
    _, m, u, _ = model()
    m.unit_system = units.consistent(length="mm", time="s", force="N")
    card = m.review(target=u, check_quality=True)
    assert card["element_audit"]["quality"]["invalid_cells"] == 0
    (tmp_path/"agentfem.toml").write_text('[project]\nname="review"\n')
    (tmp_path/"case.py").write_text('raise AssertionError("never run me")')
    path = tmp_path/"review.json"

    def check(expected):
        path.write_text(json.dumps(card, allow_nan=False))
        assert cli.main(["check", "--project", str(tmp_path), "--review", str(path), "--json"]) == expected
        output = capsys.readouterr().out
        if MPI.COMM_WORLD.rank:
            assert not output
            return
        report = json.loads(output)
        assert report["model_executed"] is False
        assert report["saved_review"]["current_case_match"] == "not_checked"

    check(0)
    card["constraints"][0]["status"] = "not_checked"
    check(0)
    card["constraints"][0]["status"] = "checked"
    card["model"]["unit_system"]["derived"]["stress"] = "Pa"
    check(2)
    card["model"]["unit_system"]["derived"]["stress"] = "N/mm^2"
    card["element_audit"]["quality"]["invalid_cells"] = 1
    check(2)
    card.pop("element_audit")
    check(2)


def test_saved_review_rejects_missing_or_inconsistent_evidence(tmp_path):
    from agentfem import units
    from agentfem._review_evidence import check_saved_review

    _, m, u, right = model()
    m.traction((0., -5.), on=right)
    m.unit_system = units.consistent(length="mm", time="s", force="N")
    card = m.review(target=u, check_quality=True)
    path = tmp_path / "review.json"

    def review():
        path.write_text(json.dumps(card, allow_nan=False))
        return check_saved_review(path)

    assert review()["errors"] == []
    for name in ("material_regions", "constraints", "loads"):
        row = card[name].pop()
        assert review()["errors"]
        card[name].append(row)
    card["constraints"][0]["owned_scalar_dof_count"] = 0
    assert review()["errors"]
    card["constraints"][0]["status"] = "not_checked"
    assert review()["unchecked"] == ["constraints[0]"]
    card["loads"][0]["reference_measure"] = 0.
    assert review()["errors"]


def test_collective_quality_switch():
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("requires multiple ranks")
    _, m, u, _ = model()
    with pytest.raises(RuntimeError, match="review communication plan.*differs across MPI ranks"):
        m.review(target=u, check_quality=MPI.COMM_WORLD.rank == 0)


def test_cartesian_moment_against_known_lever_arm():
    from agentfem import units
    from agentfem._review_evidence import result_evidence
    _, m, u, right = model()
    m.unit_system = units.consistent(length="mm", time="s", force="N")
    m.traction((0., -5.), on=right)
    result = m.step(target=u).solve_result()
    moment = result.metadata["static_equilibrium"]["moment_about_origin"]
    assert moment["external"] == pytest.approx(-10.)
    assert moment["reaction"] == pytest.approx(10.)
    assert "moment_balance_error" not in result.quantities
    assert "relative_moment_balance_error" not in result.quantities
    evidence = result_evidence(result.manifest(), "result.json")["balances"]["moment"]
    assert evidence["moment_balance_error"] == {"value": moment["absolute_error"], "unit": "N mm"}
    assert evidence["relative_moment_balance_error"] == {"value": moment["relative_error"], "unit": "1"}
    assert moment["relative_error"] < 1e-10


def test_moment_unloaded_has_no_relative_error():
    _, m, u, _ = model()
    result = m.step(target=u).solve_result()
    from agentfem._review_evidence import result_evidence
    moment = result.metadata["static_equilibrium"]["moment_about_origin"]
    assert moment["absolute_error"] == 0. and moment["relative_error"] is None
    evidence = result_evidence(result.manifest(), "result.json")
    assert evidence["balances"]["moment"] == {"moment_balance_error": {"value": 0., "unit": None}}


def test_3d_static_moment_against_face_centroid():
    domain = mesh.cuboid((0., 0., 0.), (2., 1., 1.), (4, 2, 2),
                         cell_type="hexahedron", comm=MPI.COMM_WORLD)
    m = models.create(study=studies.static_solid(dimension=3), mesh=domain)
    u = m.field(fields.displacement(domain))
    m.material(constitutive.isotropic_elastic(young=1000., poisson=.3, density=1.))
    m.clamp(u, on=mesh.face(domain, axis="x", value=0.))
    m.traction((0., 0., -2.), on=mesh.face(domain, axis="x", value=2.))
    result = m.step(target=u).solve_result()
    moment = result.metadata["static_equilibrium"]["moment_about_origin"]
    np.testing.assert_allclose(moment["external"], [-1., 4., 0.], atol=1e-10)
    np.testing.assert_allclose(moment["reaction"], [1., -4., 0.], atol=1e-10)
    assert moment["relative_error"] < 1e-10
