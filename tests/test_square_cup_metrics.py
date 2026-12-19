# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent measurement and negative controls for the L5 evidence reader."""
from pathlib import Path
import runpy

import numpy as np
import pytest

cup = runpy.run_path(str(Path(__file__).resolve().parents[1]/"validation/spatial_shell/square_cup.py"))


def test_draw_in_uses_undeformed_edge_stations_and_diagonal_projection():
    x = np.array([[75,75,0], [75,0,0], [0,75,0.]])
    u = np.array([[-10.,-12.,1.], [-28.,0.,5.], [0.,-30.,6.]])
    values = cup["measure"](x,u)
    assert values == pytest.approx(dict(Dx=28., Dy=30., Dd=22/np.sqrt(2)))
    report = cup["compare"](values)
    assert report["Dx"]["inside"] and report["Dd"]["inside"]
    assert not report["Dy"]["inside"]
    assert report["Dy"]["distance_mm"] == pytest.approx(.42)
    with pytest.raises(ValueError,match="gauges"):
        cup["measure"](x[:2],u[:2])


def test_balanced_forces_alone_cannot_certify_holder_or_stroke():
    def tool(z, force):
        return dict(translation=[0.,0.,z], resultant=dict(force=[0.,0.,force]),
                    max_penetration=.03, friction_dissipation=1.)
    rows = [dict(time=0.,increment=0,initial=True)]
    for i,t in enumerate([1.,16.,41.],1):
        rows.append(dict(increment=i, time=t, tools=dict(
            punch=tool(1.-t,-500.), die=tool(0.,4650.), holder=tool(-.01*i,-4150.))))
    assert cup["balance"](rows)["quarter_balance_N"] == 0.
    rows[-1]["tools"]["holder"]["resultant"]["force"][2] += 1.
    rows[-1]["tools"]["die"]["resultant"]["force"][2] -= 1.
    with pytest.raises(ValueError,match="holder force"):
        cup["balance"](rows)
    rows[-1]["tools"]["punch"]["translation"][2] = -39.
    with pytest.raises(AssertionError):
        cup["balance"](rows)
