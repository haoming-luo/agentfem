# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Associated plane-stress Drucker-Prager with optional peak strength."""
from dataclasses import dataclass

import numpy as np

from .small_strain_user_material import (
    MaterialParameter, MaterialParameterSchema, SmallStrainMaterialPointOutput,
    small_strain_tangent_convention,
)
from .user_material import MaterialStateSchema, MaterialStateVariable


@dataclass(frozen=True)
class PlaneStressDruckerPrager:
    """Cone q + a tr(sigma) <= k, tension positive, q = von Mises.

    Optional initial_intercept >= intercept delays the first return.
    On crossing that surface the strength drops immediately to intercept
    and remains there. Both cones share the same normal law. This ideal
    local drop has no fracture-energy regularization.

    This reduced material accepts only planar kinematics, no temperature,
    hardening, non-associated flow or separate cap. The bound |a| < 1/2
    makes the plane-stress section of the cone a closed ellipse.
    """
    young: float
    poisson: float
    pressure_slope: float
    intercept: float
    initial_intercept: float | None = None
    name = "Plane-stress associated Drucker-Prager"
    reduced_kinematics = "plane_stress"
    rate_independent = True
    provides_stored_energy_density = True
    provides_dissipation_density_increment = True
    state_schema = MaterialStateSchema("plane_stress_dp", (
        MaterialStateVariable("plastic_strain", shape=(3, 3), unit="1", output_name="PE"),
    ), version="1")
    parameter_schema = MaterialParameterSchema("plane_stress_dp", (
        MaterialParameter("young", unit="Pa", lower=0.),
        MaterialParameter("poisson", unit="1", lower=-1., upper=.5),
        MaterialParameter("pressure_slope", unit="1", lower=-.5, upper=.5),
        MaterialParameter("intercept", unit="Pa", lower=0.),
    ), version="1")
    tangent_convention = small_strain_tangent_convention(shear_convention="engineering")

    def __post_init__(self):
        if self.initial_intercept is not None:
            if self.initial_intercept < self.intercept:
                raise ValueError("initial_intercept must be >= intercept.")
            object.__setattr__(self, "state_schema", MaterialStateSchema(
                "plane_stress_dp", self.state_schema.variables + (
                    MaterialStateVariable("yielded", shape=(), unit="1", output_name="YIELDED"),
                ), version="2"))
            object.__setattr__(self, "parameter_schema", MaterialParameterSchema(
                "plane_stress_dp", self.parameter_schema.parameters + (
                    MaterialParameter("initial_intercept", unit="Pa", lower=0.),
                ), version="2"))
        self.parameter_schema.validate(self.parameters)
        if self.young <= 0 or self.intercept <= 0 or not -1 < self.poisson < .5:
            raise ValueError("Require E>0, k>0, -1<nu<0.5.")
        if abs(self.pressure_slope) >= .5:
            raise ValueError("The plane-stress ellipse requires |pressure_slope| < 0.5.")

    @property
    def parameters(self):
        return {p.name: float(getattr(self, p.name)) for p in self.parameter_schema.parameters}

    def summary(self):
        return dict(name=self.name, parameters=self.parameters, kind="plane_stress_drucker_prager",
                    flow="associated", hardening="perfect" if self.initial_intercept is None else
                    "instantaneous_drop", state_schema=self.state_schema.summary())

    def update(self, point):
        if point.parameters != self.parameters or point.temperature is not None or point.field_variables:
            raise ValueError("Use this provider's fixed mechanical parameters only.")
        eps = point.strain_new
        dual = self.initial_intercept is not None
        if point.state_old.size != (10 if dual else 9) or (dual and point.state_old[9] not in (0, 1)):
            raise ValueError("Invalid state for the selected cone law.")
        yielded = dual and bool(point.state_old[9])
        pe = point.state_old[:9].reshape(3, 3).copy()
        if not np.allclose(pe, pe.T, rtol=0., atol=1.e-13) or np.any(pe[2, :2]):
            raise ValueError("Expected symmetric plastic strain without transverse shears.")
        e = eps - pe
        trial = np.array([e[0, 0], e[1, 1], 2.*e[0, 1]])
        nu, a, k = self.poisson, self.pressure_slope, self.intercept
        compliance = np.array([[1.,-nu,0.],[-nu,1.,0.],[0.,0.,2.*(1.+nu)]])/self.young
        Q = np.array([[1.,-.5,0.],[-.5,1.,0.],[0.,0.,3.]])
        p = np.array([a, a, 0.])
        # Equivalent ellipse g=(q²-(k-p.s)²)/2; its gradient is H.s+k*p.
        # For |a|<1/2 the negative square-root branch is impossible.
        H = Q - np.outer(p, p)
        multiplier = 0.
        for iteration in range(45):
            inverse = np.linalg.inv(compliance + multiplier*H)
            s = inverse @ (trial - multiplier*k*p)
            if (iteration == 0 and dual and not yielded
                    and np.sqrt(s@Q@s) + p@s <= self.initial_intercept):
                break
            normal = H@s + k*p
            g = .5*(s@H@s - k*k) + k*(p@s)
            direction = inverse @ normal
            if abs(g) <= 5.e-14*k*k or (iteration == 0 and g < 0.):
                break
            # Monotone Newton return from outside; -dg/dlambda = n^T A^-1 n.
            multiplier += g / (normal@direction)
        else:
            raise RuntimeError("Plane-stress Drucker-Prager return failed to converge.")
        tangent = inverse
        if multiplier > 0.:
            tangent = inverse - np.outer(direction, direction)/(normal@direction)
            pe[0,0] += multiplier*normal[0]
            pe[1,1] += multiplier*normal[1]
            pe[0,1] += .5*multiplier*normal[2]
            pe[1,0] = pe[0,1]
            pe[2,2] += multiplier*(-.5*(s[0]+s[1]) + a*(k-p@s))
        matrix = np.zeros((6,6))
        matrix[np.ix_([0,1,3],[0,1,3])] = tangent
        return SmallStrainMaterialPointOutput(
            cauchy_stress=np.array([[s[0],s[2],0.],[s[2],s[1],0.],[0.,0.,0.]]),
            consistent_tangent=matrix, state_schema=self.state_schema,
            state_new=np.r_[pe.ravel(), float(yielded or multiplier > 0.)] if dual else pe.ravel(),
            tangent_convention=self.tangent_convention, stored_energy_density=.5*s@compliance@s,
            dissipation_density_increment=multiplier*k*(k-p@s),
        )
