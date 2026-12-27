# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check a user-supplied UFL measure without changing UFL call semantics."""

import pytest
import ufl
from mpi4py import MPI
from agentfem import mesh, results


def test_explicit_measure_preserves_selection_and_traction_resultant():
    domain = mesh.cuboid((0., 0., -4.), (2., 2., 0.), (1, 1, 2),
                         cell_type="hexahedron", comm=MPI.COMM_SELF)
    top = mesh.face(domain, axis="z", value=0., tag=21)
    ds = top.measure(degree=2)
    assert type(ds) is ufl.Measure
    audit = top.audit(measure=ds, strict=True, traction=(0., 0., 1.e5))
    assert audit["measure_tag"] == 21
    assert audit["measure"] == pytest.approx(4.)
    assert audit["selected_region_resultant"] == pytest.approx((0., 0., 4.e5))
    assert results.integral(1.e5, measure=ds, comm=domain.comm) == pytest.approx(4.e5)
    wrong = top.measure()
    assert results.integral(1.e5, measure=wrong, comm=domain.comm) == pytest.approx(4.e6)
    assert not top.audit(measure=wrong)["valid"]
    with pytest.raises(ValueError, match="entire exterior"):
        top.audit(measure=wrong, strict=True)
    other = mesh.face(domain, axis="z", value=-4., tag=21)
    with pytest.raises(ValueError, match="does not match"):
        top.audit(measure=other.measure, strict=True)
    with pytest.raises(ValueError, match="traction"):
        top.audit(traction=(1., 2.))
