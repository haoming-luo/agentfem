# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Recover measured width/thickness ratios from independent uniaxial directions."""
import numpy as np
import pytest

from agentfem.constitutive import Hill48Plasticity


@pytest.mark.parametrize("data", [(1.,1.,1.), (1.79,1.51,2.27), (.6,.83,1.4)])
def test_lankford_associated_flow(data):
    ratios = Hill48Plasticity.ratios_from_lankford(
        r0=data[0], r45=data[1], r90=data[2], shear13=.92, shear23=1.07)
    assert ratios[4:] == (.92, 1.07)
    law = Hill48Plasticity(young=206000., poisson=.3, ratios=ratios,
                           plastic_strain=(0., 1.), yield_stress=(100., 200.)).law
    for angle, r in zip(np.deg2rad([0.,45.,90.]), data):
        direction = np.array([np.cos(angle), np.sin(angle), 0.])
        width = np.cross([0.,0.,1.], direction)
        q, flow = law.response(np.outer(direction, direction))
        if angle == 0.:
            assert q == pytest.approx(1.)
        assert np.trace(flow) == pytest.approx(0., abs=1.e-13)
        assert (width @ flow @ width)/flow[2,2] == pytest.approx(r, abs=1.e-12)


@pytest.mark.parametrize("bad", [0., -1., np.nan, np.inf])
def test_lankford_rejects_unphysical_ratios(bad):
    with pytest.raises(ValueError, match="Lankford"):
        Hill48Plasticity.ratios_from_lankford(r0=1.,r45=bad,r90=1.)
