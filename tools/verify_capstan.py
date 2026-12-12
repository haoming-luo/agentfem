"""Flexible belt on a fixed cylinder: solve sector force balance, not a shell job."""

import json
import numpy as np
from scipy.optimize import root
from agentfem import boundary_models as bm


def directions(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c, 0, s]), np.array([-s, 0, c])


def wrap(sign=1, n=32):
    radius, width, beta, inlet, mu = 5.0, 5.0, np.pi / 2, 100.0, 0.144
    surface = bm.rigid_cylinder((0, 0, 0), (0, 1, 0), radius)
    normal = bm.frictionless_penalty_contact_law(10000.0)
    friction = bm.penalty_coulomb_friction_law(mu, 20.0)
    step = beta / n
    area = width * radius * step  # nominal cylindrical area; penalty gap enforces p
    tension = inlet
    pressure, shear = [], []
    reaction = np.zeros(3)
    for i in range(n):
        radial, tangent = directions((i + 0.5) * step)
        tin, tout = directions(i * step)[1], directions((i + 1) * step)[1]

        def forces(y, radial=radial, tangent=tangent):
            # Unknown indentation in micrometres, unknown downstream tension in N.
            nr = normal.evaluate(surface.project([(radius - y[0] * 0.001) * radial]))
            tr = friction.evaluate(
                point_ids=(0,),
                normal_response=nr,
                relative_displacement_increment=[sign * tangent],
            )
            return nr, tr

        def residual(y, tout=tout, tin=tin, tension=tension, forces=forces):
            nr, tr = forces(y)
            traction = (
                nr.contact_tractions_on_structure + tr.contact_tractions_on_structure
            )
            return (y[1] * tout - tension * tin + area * traction[0])[[0, 2]]

        ans = root(residual, [0.4, tension])
        if not ans.success or np.linalg.norm(residual(ans.x)) > 1.0e-8:
            raise RuntimeError(f"Unbalanced belt sector {i}: {ans.message}")
        nr, tr = forces(ans.x)
        assert tr.sliding[0]
        tau = tr.contact_tractions_on_structure[0]
        pressure.append(nr.pressures[0])
        shear.append(-tau @ tangent)
        reaction += area * (nr.contact_tractions_on_structure[0] + tau)
        tension = ans.x[1]
    expected = (
        inlet * np.exp(sign * mu * (np.arange(n) + 0.5) * step) / (width * radius)
    )
    force = area * sum(shear)
    target_force = inlet * np.expm1(sign * mu * beta)
    inferred = np.log(tension / inlet) / (sign * beta)
    np.testing.assert_allclose(
        reaction, inlet * directions(0)[1] - tension * directions(beta)[1], atol=1e-7
    )
    np.testing.assert_allclose(pressure, expected, rtol=0.001)
    np.testing.assert_allclose(shear, sign * mu * expected, rtol=0.001)
    np.testing.assert_allclose([force, inferred], [target_force, mu], rtol=0.001)
    return dict(
        direction=sign,
        sectors=n,
        outlet_N=tension,
        inverse_mu=inferred,
        friction_integral_N=force,
        peak_pressure_relative_error=float(max(abs(pressure / expected - 1))),
    )


def stick_cycle():
    surface = bm.rigid_plane(point=(0, 0), normal=(0, 1))
    law = bm.penalty_coulomb_friction_law(0.144, 20.0)
    # Independent piecewise stiffness/cap targets, including reversed slip and opening.
    old = None
    rows = []
    for gap, du, expected in [
        (-0.05, 0.02, -0.4),
        (-0.05, 0.03, -0.72),
        (-0.05, -0.02, -0.32),
        (-0.05, -0.08, 0.72),
        (0.01, 0, 0),
        (-0.05, 0, 0),
    ]:
        nr = bm.frictionless_penalty_contact_law(100.0).evaluate(
            surface.project([(0, gap)])
        )
        tr = law.evaluate(
            point_ids=(0,),
            normal_response=nr,
            relative_displacement_increment=[(du, 0)],
            accepted=old,
        )
        actual = tr.contact_tractions_on_structure[0, 0]
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        np.testing.assert_allclose(
            tr.record.elastic_slips[0], [-expected / 20, 0], atol=1e-12
        )
        old = tr.record
        rows.append(float(actual))
    return rows


if __name__ == "__main__":
    print(
        json.dumps(
            dict(wrap=[wrap(s) for s in [1, -1]], stick_traction_MPa=stick_cycle()),
            indent=2,
        )
    )
