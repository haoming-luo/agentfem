"""Global balance normalization must survive cancellation and unit changes."""
from types import SimpleNamespace

import numpy as np
import pytest
from dolfinx import fem, mesh
from mpi4py import MPI

from agentfem.results import quantities


def _reaction(values):
    domain = mesh.create_unit_interval(MPI.COMM_SELF, len(values) - 1)
    field = fem.Function(fem.functionspace(domain, ("Lagrange", 1)))
    field.x.array[:] = values
    return SimpleNamespace(reaction_field=lambda: field)


@pytest.mark.parametrize('factor', [1.e-12, 1., 1.e12])
def test_cancelling_loads_retain_a_finite_scale(monkeypatch, factor):
    # Equal/opposite loading has zero net resultant but nonzero force activity.
    monkeypatch.setattr(quantities, '_external_force_evidence',
                        lambda problem: (np.array([0., 0.]), 200.*factor))
    monkeypatch.setattr(quantities, 'reaction_resultant',
                        lambda problem: np.array([2.*factor, 0.]))
    report = quantities.static_force_balance(_reaction([2.*factor, 0.]))
    assert report.absolute_error == pytest.approx(2.*factor)
    assert report.normalization_force == pytest.approx(200.*factor)
    assert report.relative_error == pytest.approx(.01)


def test_unloaded_zero_state_has_zero_error(monkeypatch):
    monkeypatch.setattr(quantities, '_external_force_evidence', lambda problem: (0., 0.))
    monkeypatch.setattr(quantities, 'reaction_resultant', lambda problem: 0.)
    report = quantities.static_force_balance(_reaction([0., 0., 0.]))
    assert report.relative_error == report.absolute_error == report.normalization_force == 0.
