"""Recoverable work of a normal contact law, independent of tool geometry."""
import numpy as np
import pytest


@pytest.mark.parametrize("closure", [-0.4, 0., 1e-7, 0.009, 0.011, 0.2, 1., 2.])
def test_work_equals_integrated_pressure(closure):
    from scipy.integrate import quad
    from agentfem.boundary_models._soft_pressure import exponential_normal_energy

    clearance, pressure = 0.37, 12.
    gap = clearance*(1-closure)
    expected = clearance*pressure/np.expm1(1.)*quad(
        lambda x: x*np.expm1(x), 0, max(closure, 0.)
    )[0]
    energy = float(exponential_normal_energy(gap, clearance=clearance, pressure_at_touch=pressure))
    assert energy == pytest.approx(expected, rel=5e-9, abs=0)
