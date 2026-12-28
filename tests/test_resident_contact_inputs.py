# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Registered Hex8 open patches against the original Q1 contact operator."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")
from agentfem._deformable_q1_contact import DeformableQ1Penalty
from agentfem._interface_quadrilateral import BilinearReferenceTrace
from agentfem.boundary_models._resident_contact import bind_contact
from agentfem.boundary_models.deformable_pair import DeformableContactPair
from agentfem.mechanics._resident_inputs import contact_inputs


def _mesh():
    primary = BilinearReferenceTrace(
        [[x, y, 0.] for y in (0., 1.) for x in (0., 1., 2.)],
        [[0, 1, 4, 3], [1, 2, 5, 4]], tolerance=1.e-12)
    secondary = BilinearReferenceTrace(
        [[.9, .25, .04], [1.15, .28, .07], [1.16, .82, .08], [.88, .75, .06]],
        [[0, 1, 2, 3]], tolerance=1.e-12)
    coords = np.vstack((primary.vertices, secondary.vertices,
                        primary.vertices - [0., 0., .25], secondary.vertices + [0., 0., .25]))
    cells = np.array([[10, 11, 13, 14, 0, 1, 3, 4], [11, 12, 14, 15, 1, 2, 4, 5],
                      [6, 7, 9, 8, 16, 17, 19, 18]])
    order = np.random.default_rng(7).permutation(len(coords))
    xyz = np.empty_like(coords)
    xyz[order] = coords
    pair = DeformableContactPair(secondary, primary, order[6:10], order[:6],
                                 np.array([True, False, True, True]), 180., .5)
    return xyz, order[cells], pair


@pytest.mark.parametrize("device", ["numpy", "torch-cpu"])
def test_registered_weight_mask_and_crossing_to_next_patch(device):
    xyz, cells, p = _mesh()
    xp = np if device == "numpy" else pytest.importorskip("torch")
    upload = np.copy if xp is np else xp.as_tensor
    options, = contact_inputs((p,), .25, xyz, cells)
    plan = bind_contact(xp, upload, xyz, [options])
    reference = DeformableQ1Penalty(p.secondary, p.primary, candidate_nodes=p.candidate_nodes,
                                    penalty=p.penalty, search_radius=p.search_radius)
    assert np.ptp(p.secondary.nodal_measures) > 1.e-4
    np.testing.assert_array_equal(plan.query, p.secondary_dofs[p.candidate_nodes])
    old = xyz
    winners = []
    for dx, dz in ((0., 0.), (.1, -.1), (.18, -.11)):
        end = xyz.copy()
        end[p.secondary_dofs] += [dx, 0., dz]
        end[p.primary_dofs, 2] += -.1 * dz
        du = end - xyz
        ref = reference.evaluate(du[p.secondary_dofs], du[p.primary_dofs])
        winners.append(ref.primary_nodes[0, 0])
        sec, pri, gaps, energy, ok = plan.evaluate(upload(end), previous=upload(old))
        assert ok
        residual = np.zeros_like(end)
        np.add.at(residual, plan.incidence, np.vstack((sec, pri)))
        np.testing.assert_allclose(gaps, ref.projection.signed_gaps, atol=2.e-14, rtol=0.)
        np.testing.assert_allclose(np.asarray(energy).sum(), ref.potential_energy, atol=2.e-14, rtol=0.)
        np.testing.assert_allclose(residual[p.primary_dofs], ref.primary_residual, atol=2.e-13, rtol=0.)
        np.testing.assert_allclose(residual[p.secondary_dofs], ref.secondary_residual, atol=2.e-13, rtol=0.)
        old = end
    assert winners[0] == 0 and winners[-1] == 1
