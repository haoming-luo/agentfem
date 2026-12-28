# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Single normal-stress constraint on a small-strain material point."""

from dataclasses import replace
from numbers import Integral

import numpy as np

from .plane_stress import PlaneStressReduction, _norm
from .small_strain_user_material import (
    SmallStrainUserMaterial, _require_small_strain_convention, validated_small_strain_update,
)
from .user_material import MaterialStateSchema, MaterialStateVariable


class SmallStrainPlaneStress:
    """Adapt a full 3D update to xy plane stress (scalar thickness solve).

    For a 2D Study use the default. The parent must have reflection symmetry
    in the xy plane. A different, explicit mode, embedded_axis=0, 1 or 2,
    retains 3D shear strains and condenses only that normal stress. It is for
    3D meshes whose normal extension is kinematically suppressed: unconstrained
    normal extension would have zero stiffness. Neither mode adds shell DOFs.

    EPS_NORMAL stores the accepted normal strain. No update or line search
    uses trial history as input to another trial.
    """

    def __init__(self, material, *, reduction: PlaneStressReduction, embedded_axis=None):
        if (not isinstance(material, SmallStrainUserMaterial)
                or getattr(material, "reduced_kinematics", None) is not None
                or isinstance(material, SmallStrainPlaneStress)):
            raise TypeError("Expected a full three-dimensional small-strain material.")
        _require_small_strain_convention(material.tangent_convention)
        if not isinstance(reduction, PlaneStressReduction):
            raise TypeError("Declare a PlaneStressReduction policy.")
        if embedded_axis is not None and (
            isinstance(embedded_axis, bool) or not isinstance(embedded_axis, Integral)
            or embedded_axis not in (0, 1, 2)
        ):
            raise ValueError("embedded_axis must be None, 0, 1 or 2.")
        self.axis = 2 if embedded_axis is None else int(embedded_axis)
        self.requires_cartesian_3d = embedded_axis is not None
        self.reduced_kinematics = "plane_stress" if embedded_axis is None else None
        self.material, self.reduction = material, reduction
        self.name = f"Small strain normal stress reduction: {material.name}"
        self.parameter_schema = material.parameter_schema
        self.tangent_convention = material.tangent_convention
        self.state_schema = MaterialStateSchema(
            f"{material.state_schema.name}_normal_{self.axis}",
            (*material.state_schema.variables, MaterialStateVariable(
                "EPS_NORMAL", unit="1", description="Condensed normal strain.")),
            version=material.state_schema.version)
        self.parameters = self.parameter_schema.validate(getattr(material, "parameters", {}))
        self.stored_energy_component_names = tuple(getattr(material, "stored_energy_component_names", ()))
        self.stress_unit = getattr(material, "stress_unit", None)
        for key in ("rate_independent", "stress_free_initial_state", "requires_temperature",
                    "provides_stored_energy_density", "provides_dissipation_density_increment"):
            setattr(self, key, getattr(material, key, False))

    def summary(self):
        policy = self.reduction
        return dict(kind="small_strain_plane_stress", name=self.name, normal_axis=self.axis,
                    embedded=self.reduced_kinematics is None, symmetry=policy.symmetry,
                    relative_tolerance=policy.relative_tolerance, absolute_tolerance=policy.absolute_tolerance,
                    maximum_iterations=int(policy.maximum_iterations),
                    maximum_backtracks=int(policy.maximum_backtracks),
                    parameters=dict(self.parameters), state_schema=self.state_schema.summary(),
                    parameter_schema=self.parameter_schema.summary(),
                    tangent_convention=self.tangent_convention.summary(),
                    parent=self.material.summary() if callable(getattr(self.material, "summary", None))
                    else self.material.name)

    def update(self, point):
        axis, policy = self.axis, self.reduction
        planar = self.reduced_kinematics is not None
        if point.state_schema != self.state_schema:
            raise ValueError("Incompatible plane-stress state.")
        for e in (point.strain_old, point.strain_new):
            if abs(e[axis,axis]) > 1.e-13 or (planar and np.any(e[2,:2])):
                raise ValueError("Normal strain must be suppressed; 2D also requires zero transverse shear.")
        previous = point.strain_old.copy()
        previous[axis,axis] = point.state_old[-1]

        def evaluate(value):
            strain = point.strain_new.copy()
            strain[axis,axis] = value
            trial = replace(point, strain_old=previous, strain_new=strain,
                            state_schema=self.material.state_schema, state_old=point.state_old[:-1])
            return validated_small_strain_update(self.material, trial)

        value = previous[axis,axis]
        response = evaluate(value)
        scale = max(_norm(response.cauchy_stress), _norm(response.consistent_tangent))
        tol = policy.absolute_tolerance + policy.relative_tolerance*scale
        if not np.isfinite(tol):
            raise ValueError("Nonfinite transverse stress tolerance.")
        for iteration in range(policy.maximum_iterations+1):
            C = response.consistent_tangent
            residual = response.cauchy_stress[axis,axis]
            stiffness = _norm(C)
            if C[axis,axis] <= 64*np.finfo(float).eps*stiffness:
                raise RuntimeError("Positive normal stiffness required for plane stress.")
            if abs(residual) <= tol:
                if planar:
                    shear, plane = [4,5], [0,1,2,3]
                    coupling = max(_norm(C[np.ix_(shear,plane)]), _norm(C[np.ix_(plane,shear)]))
                    if (coupling > max(policy.relative_tolerance,1.e-10)*stiffness or
                            _norm(response.cauchy_stress[2,:2]) > tol):
                        raise ValueError("Transverse shear violates the declared reflection symmetry.")
                A = C - np.outer(C[:,axis]/C[axis,axis], C[axis,:])
                A[axis,:] = A[:,axis] = 0.
                if planar:
                    A[4:,:] = A[:,4:] = 0.
                return replace(response, state_schema=self.state_schema,
                               state_new=np.r_[response.state_new,value], consistent_tangent=A,
                               diagnostics={**response.diagnostics, "normal_equilibrium": {
                                   "iterations": iteration, "residual": float(residual)}})
            if iteration == policy.maximum_iterations:
                break
            delta = -residual/C[axis,axis]
            for _ in range(policy.maximum_backtracks):
                trial = evaluate(value + delta)
                if abs(trial.cauchy_stress[axis,axis]) < abs(residual):
                    value, response = value + delta, trial
                    break
                delta *= .5
            else:
                raise RuntimeError("Normal stress line search failed.")
        raise RuntimeError("Normal stress equilibrium did not converge.")
