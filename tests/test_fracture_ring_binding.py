# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Binding is local to a J sweep; quadrature, signs and path identity stay observable."""
import dolfinx
from dolfinx import fem
from mpi4py import MPI
import numpy as np
import pytest
import ufl

from agentfem import assembly, fracture, mesh


def _problem():
    d = mesh.rectangle((0., 0.), (2., 1.), (16, 8), cell_type="quadrilateral", comm=MPI.COMM_WORLD)
    face = mesh.boundary(d, lambda x: np.isclose(x[1], 0.) & (x[0] <= 1.), tag=1)
    tip = fracture.crack_set(fracture.segment("lip", start=(0., 0.), end=(1., 0.))).tip("lip:end")
    x = ufl.SpatialCoordinate(d)
    u = ufl.as_vector((0., x[0]))
    return (d, ufl.Identity(2), u), dict(tip=tip, symmetry_factor=2.,
                                         face_tractions=[(face, (0., 3.))], source_density=1.)


def test_one_binding_per_signed_term_across_ordered_radii(monkeypatch):
    args, options = _problem()
    radii = (.75, .25, .5, .25)
    paths = fracture.dolfinx_j_integral_paths
    expected = [paths(*args, integration_radii=[r], **options)[0] for r in radii]
    bindings = []
    make = assembly.make_form

    def bind(form):
        bindings.append(form)
        return make(form)

    monkeypatch.setattr(assembly, "make_form", bind)
    rings = paths(*args, integration_radii=iter(radii), **options)
    assert len(bindings) == 4  # active disk, bulk, crack lip, source
    for ring, scalar, radius in zip(rings, expected, radii, strict=True):
        assert ring.radius == radius and ring.tip is options["tip"]
        for term in ("bulk", "face_work", "correction", "total"):
            assert getattr(ring, term) == pytest.approx(getattr(scalar, term), rel=1.e-12, abs=1.e-13)
        # Integral of (1-s²)^3 along the lip is 16/35; half-disk area integral is pi R²/8.
        assert ring.face_work == pytest.approx(6. * radius * 16 / 35, abs=1.e-12)
        assert ring.correction == pytest.approx(np.pi * radius**2 / 4, abs=2.e-6)
        assert ring.total == ring.bulk + ring.correction - ring.face_work
    assert rings[1] == rings[-1]
    # A second sweep must bind a fresh mesh and fresh loads.
    other, different = _problem()
    different["source_density"] = -1.
    negative = paths(*other, integration_radii=radii, **different)
    assert len(bindings) == 8
    np.testing.assert_allclose([p.correction for p in negative], [-p.correction for p in rings])


def test_every_disk_needs_active_quadrature():
    args, options = _problem()
    with pytest.raises(ValueError, match="no active"):
        fracture.dolfinx_j_integral_paths(*args, integration_radii=(.5, 1.e-8), **options)


def test_two_tractions_and_nonuniform_axisymmetric_terms_match_scalar_paths():
    args, options = _problem()
    d, _, u = args
    x, y = ufl.SpatialCoordinate(d)
    face, _ = options["face_tractions"][0]
    opts = dict(tip=options["tip"], axisymmetric=True, quadrature_degree=6,
                face_tractions=[(face, (0., 2.)), (face, (0., -1.))],
                source_density=y-x, strain_energy_density=x*y)
    stress = ufl.diag(ufl.as_vector((x, y, 1.)))
    paths = fracture.dolfinx_j_integral_paths
    rings = paths(d, stress, u, integration_radii=[.5, .25], **opts)
    for ring in rings:
        scalar, = paths(d, stress, u, integration_radii=[ring.radius], **opts)
        for term in ("bulk", "face_work", "correction", "total"):
            assert getattr(ring, term) == pytest.approx(getattr(scalar, term), rel=1.e-12, abs=1.e-13)
        # The meridian weight varies with r along the lip; both applied tractions count.
        assert ring.face_work == pytest.approx(16*ring.radius/35 - ring.radius**2/8, abs=1.e-12)
    with pytest.raises((RuntimeError, ValueError), match="reach the axis"):
        paths(d, stress, u, integration_radii=(.5, 1.), **opts)


def test_foreign_field_rejected_before_binding_on_all_ranks(monkeypatch):
    args, options = _problem()
    other, _ = _problem()
    bad = args[0].comm.rank == 0
    if bad:
        options["source_density"] = ufl.SpatialCoordinate(other[0])[0]
    monkeypatch.setattr(assembly, "make_form", lambda *_: pytest.fail("late rejection"))
    with pytest.raises((RuntimeError, ValueError), match="integration mesh"):
        fracture.dolfinx_j_integral_paths(*args, integration_radii=(.5, .25), **options)


@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="requires distinct ranks")
def test_radius_order_must_agree_before_binding(monkeypatch):
    args, options = _problem()
    radii = (.25, .5) if args[0].comm.rank else (.5, .25)
    monkeypatch.setattr(assembly, "make_form", lambda *_: pytest.fail("late rejection"))
    with pytest.raises(ValueError, match="every rank"):
        fracture.dolfinx_j_integral_paths(*args, integration_radii=radii, **options)


def test_installed_only_preserves_literal_forms_and_missing_kernel(monkeypatch):
    from agentfem.backends import _compiled_forms

    args, options = _problem()
    paths = fracture.dolfinx_j_integral_paths
    signatures = []
    radii = (.5, .25)

    def record(form, space):
        assert not form.constants()  # no live radius injected into the installed form
        signatures.append(form.signature())
        return form, ()

    monkeypatch.setattr(dolfinx, "has_petsc", False)
    monkeypatch.setattr(_compiled_forms, "bind", record)
    monkeypatch.setattr(fem, "assemble_scalar", lambda _: 1.)
    monkeypatch.setattr(fem, "form", lambda *_: pytest.fail("unexpected JIT"))
    for r in radii:
        paths(*args, integration_radii=[r], **options)
    expected = signatures.copy()
    signatures.clear()
    paths(*args, integration_radii=radii, **options)
    assert signatures == expected and len(signatures) == 8

    def missing(form, space):
        raise _compiled_forms.UnsupportedForm("unavailable J kernel")

    monkeypatch.setattr(_compiled_forms, "bind", missing)
    with pytest.raises(_compiled_forms.UnsupportedForm, match="unavailable"):
        paths(*args, integration_radii=radii, **options)
