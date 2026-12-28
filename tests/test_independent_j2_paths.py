# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Closed-form controls, independent of a 3-D return solver or shell kinematics."""
import numpy as np
import pytest

from agentfem.constitutive import J2LinearIsotropicHardening
from agentfem.mechanics import generalized_section as section


def path_errors(hardening, nu):
    """Rotate loading after unloading. Each plastic leg is exactly proportional.

    d is a stress direction of unit von Mises norm. n is the corresponding
    associated flow in engineering strain coordinates (d dot n = 1).
    Cases end each plastic leg at a specified increment in accumulated strain,
    so the imposed strains are known from elasticity and normality alone.
    """
    E, Y, H = 210000., 245., hardening  # MPa
    law = J2LinearIsotropicHardening(E, nu, Y, H)
    S = np.array([[1., -nu, 0.], [-nu, 1., 0.], [0., 0., 2*(1+nu)]])/E
    legs = [
        ([1., 0., 0.], [1., -.5, 0.], .003),
        ([0., 0., 1/np.sqrt(3.)], [0., 0., np.sqrt(3.)], .001),
        ([0., 0., -1/np.sqrt(3.)], [0., 0., -np.sqrt(3.)], .002),
        ([1., 1., 0.], [.5, .5, 0.], .003),
        ([-1., -1., 0.], [-.5, -.5, 0.], .001),
    ]
    plastic = np.zeros(3)
    accumulated = 0.
    expected_plastic = np.zeros(3)
    expected_accumulated = 0.
    errors = np.zeros(5)
    for direction, flow, magnitude in legs:
        d, n = np.asarray(direction), np.asarray(flow)
        # Two plastic increments per direction, followed by elastic unloading.
        for fraction, dp in ((.4, 0.), (1., .4*magnitude), (1., .6*magnitude), (0., 0.)):
            expected_plastic += dp*n
            expected_accumulated += dp
            target = fraction*(Y + H*expected_accumulated)*d
            strain = expected_plastic + S @ target
            stress, D, pe, p = law.plane_stress_batch(strain, plastic, accumulated)
            # Exact directional derivative on each smooth branch, avoiding
            # finite differences at a loading/unloading corner.
            defect = D @ (n + H*S @ d) - H*d if dp else E*(D @ (S @ d) - d)
            # Endpoint plastic work includes H/2*(dp)^2 above the continuous
            # plastic work; it is not all irreversible dissipation.
            work = (Y + H*expected_accumulated)*dp
            errors = np.maximum(errors, [
                np.max(abs(stress-target)), np.max(abs(pe-expected_plastic)),
                abs(p-expected_accumulated), np.max(abs(defect))/E,
                abs(stress @ (pe-plastic)-work)])
            plastic, accumulated = pe, p
    return errors


def rotating_errors(hardening):
    """Manufactured backward-Euler solution: rotate without unloading.

    Differentiate the imposed strain analytically with respect to the angle
    at *fixed* old state and plastic increment. This tests a direction that
    proportional loading cannot exercise. No continuous-time claim is made.
    """
    E, Y, nu = 210000., 245., .3
    law = J2LinearIsotropicHardening(E, nu, Y, hardening)
    S = np.array([[1., -nu, 0.], [-nu, 1., 0.], [0., 0., 2*(1+nu)]])/E
    old, p = np.zeros(3), 0.
    reference = np.zeros(3)
    dp = .00045
    errors = np.zeros(4)
    for i, theta in enumerate(np.linspace(0., 2.*np.pi, 17), start=1):
        c, s = np.cos(theta), np.sin(theta)
        strength = Y + hardening*i*dp
        sigma = strength*np.array([c, 0., s/np.sqrt(3.)])
        derivative = strength*np.array([-s, 0., c/np.sqrt(3.)])
        reference += dp*np.array([c, -.5*c, np.sqrt(3.)*s])
        strain_derivative = S @ derivative + dp*np.array([-s, .5*s, np.sqrt(3.)*c])
        stress, D, old, p = law.plane_stress_batch(reference + S @ sigma, old, p)
        errors = np.maximum(errors, [
            np.max(abs(stress-sigma)), np.max(abs(old-reference)), abs(p-i*dp),
            np.max(abs(D @ strain_derivative-derivative))/strength])
    return errors


@pytest.mark.parametrize("H", [0., 2500., 75000.])
def test_rotation_at_nonzero_stress_and_angular_tangent(H):
    errors = rotating_errors(H)
    assert np.all(errors < [1.e-8, 1.e-12, 1.e-12, 1.e-10]), errors


@pytest.mark.parametrize("nu", [0., .3, .47])
@pytest.mark.parametrize("H", [0., 2500., 75000.])
def test_tension_shear_reversal_biaxial_loading(H, nu):
    # MPa, strain, strain, normalized tangent defect, MJ/m³.
    errors = path_errors(H, nu)
    assert np.all(errors < [1.e-8, 1.e-12, 1.e-12, 1.e-10, 1.e-10]), errors


def rectangle_curve(hardening, cells):
    """Pure bending of a free rectangular section, no shell or beam element."""
    E, Y, H = 210.e9, 245.e6, hardening
    a, b = .005, .02  # half-depth, width in m
    metal = J2LinearIsotropicHardening(E, .3, Y, H)
    part = section.strip(np.linspace(-a, a, cells+1), width=b, fixed=[cells//2],
                         material=metal, name="rectangle", control="bend")
    ratio = np.array([.5, 1.25, 2., 4.])
    curvature = ratio*Y/(E*a)
    result = section.Section([part]).step(
        stations=np.arange(1, len(ratio)+1),
        controls={"bend": section.StrainPath(curvature=curvature)}).solve_result()
    # Monotonic uniaxial bilinear stress is a sum of elastic and perfectly
    # plastic responses, with weights Et/E and 1-Et/E respectively.
    eta = H/(E+H)
    elastic = (2./3.)*ratio
    perfect = np.where(ratio <= 1., elastic, 1.-1./(3.*ratio**2))
    moment = b*a*a*Y*(eta*elastic+(1.-eta)*perfect)
    return curvature, moment, result.histories["Mx"].values, result.histories["Nz"].values


@pytest.mark.parametrize("H", [0., 3.e9, 50.e9])
def test_bilinear_rectangular_section_under_pure_bending(H):
    errors = []
    for cells in (16, 64):
        _, expected, value, force = rectangle_curve(H, cells)
        np.testing.assert_allclose(force, 0., atol=1.e-7)
        # A linear strip only relaxes Poisson contraction at its centre.
        # Its unresolved within-cell second moment is I/cells**2, with
        # constrained modulus E/(1-nu**2) rather than E.
        bias = .3**2/(1.-.3**2)/cells**2
        np.testing.assert_allclose(value[0], expected[0]*(1.+bias), rtol=1.e-11)
        errors.append(np.max(abs(value/expected-1.)))
    assert errors[-1] < 2.e-4
    assert errors[-1] < errors[0]/5
