# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Small-strain Biot operators for mixed displacement and pore pressure."""
from contextlib import contextmanager

import dolfinx
import numpy as np
import ufl

from .. import _axisymmetric, fields
from ..constitutive import IsochoricDruckerPrager, QuadratureField
from ..constitutive._invariant_material import moduli
from ..constitutive.elasticity import embedded_strain
from .core import OperatorForm, force_vector


class Biot:
    """Quasistatic, isotropic solid with a continuous pore-pressure field.

    State is (displacement, pressure change) from a uniform initial
    equilibrium. Supply changes of mechanical loads from that equilibrium.
    Tension is positive; positive pore pressure subtracts alpha*p I from
    effective stress. Thermal inputs are prescribed temperature changes;
    solid expansion is linear and the fluid-content coefficient volumetric.

    Use a named mixed_unknown (vector P2, scalar P1). Compose with ordinary
    linear_system or nonlinear. Wrap each solve_result in increment() to
    commit history on normal exit only. Serial PETSc/UFL route.
    """

    def __init__(self, state, *, study, young, poisson, biot_modulus, coefficient=1.,
                 initial_mean_stress=0., initial_pressure=0., plasticity=None,
                 thermal_expansion=0., fluid_content_expansion=0.):
        if not dolfinx.has_petsc:
            raise NotImplementedError("Biot mixed forms require the PETSc/UFL runtime.")
        if getattr(state, "kind", None) != "mixed" or len(state.component_names) != 2:
            raise ValueError("Use mixed_unknown with a displacement vector then scalar pressure.")
        domain = state.space.mesh
        dim = domain.geometry.dim
        if (study.physics != "solid_mechanics" or study.dimension != dim
                or study.analysis not in ("linear_static", "nonlinear_static")
                or domain.topology.dim != dim or dim not in (2, 3)
                or study.assumption not in (("plane_strain", "axisymmetric") if dim == 2
                                             else (None, "three_dimensional"))):
            raise ValueError("Biot requires plane strain, axisymmetric or 3D solid kinematics.")
        if domain.comm.size != 1:
            raise NotImplementedError("Biot history currently requires a serial mesh.")
        blocks = state.space.ufl_element().sub_elements
        if [(s.reference_value_shape, s.degree) for s in blocks] != [((dim,), 2), ((), 1)]:
            raise ValueError("Use a quadratic displacement vector then linear scalar pressure.")
        if _axisymmetric.is_axisymmetric(study) and np.any(domain.geometry.x[:, 0] < 0.):
            raise ValueError("Axisymmetric radii must be nonnegative.")
        if not np.isfinite([young, poisson, coefficient, biot_modulus, thermal_expansion,
                            fluid_content_expansion, initial_pressure, initial_mean_stress]).all():
            raise ValueError("Require finite poromechanical parameters.")
        if not 0. <= coefficient <= 1. or biot_modulus <= 0.:
            raise ValueError("Require Biot coefficient in [0,1] and positive Biot modulus.")
        if plasticity is not None and not isinstance(plasticity, IsochoricDruckerPrager):
            raise TypeError("Only IsochoricDruckerPrager is supported for plastic flow.")
        if plasticity is not None and study.analysis != "nonlinear_static":
            raise ValueError("Plasticity requires static_solid(..., nonlinear=True).")
        self._bulk, self._shear = moduli(young, poisson)
        self._young = young
        self._state, self._study, self._domain = state, study, domain
        self._alpha, self._storage = coefficient, 1./biot_modulus
        self._thermal, self._fluid = thermal_expansion, fluid_content_expansion
        self._initial = initial_mean_stress
        self._effective = initial_mean_stress + coefficient*initial_pressure
        self._law = plasticity
        self._weight = _axisymmetric.integration_weight(domain, study)
        self._v, self._q = ufl.split(state.test)
        self._virtual = embedded_strain(self._v, study=study)
        self._previous = state.value.copy()
        self._accepted_temp = None
        self._accepted = False
        self._mode = None
        self._active = False
        self._plastic = None
        if plasticity is not None:
            if plasticity.strength(self._effective) <= 0.:
                raise ValueError("Initial stress reaches or exceeds the cone apex.")
            self._plastic = self._tensor("PlasticStrain")

    def _tensor(self, name):
        return QuadratureField.create(self._domain, name=name, degree=4, value_shape=(3, 3))

    def _work(self, loads):
        if loads is None:
            return 0
        for load in (loads if isinstance(loads, (tuple, list)) else (loads,)):
            if getattr(load, "configuration", "reference") != "reference":
                raise ValueError("Biot accepts reference-configuration loads only.")
        return force_vector(self._v, loads, study=self._study).expression

    def _kinematics(self, value):
        u, p = ufl.split(value)
        return embedded_strain(u, study=self._study), p

    def _content(self, strain, p):
        return self._alpha*ufl.tr(strain) + self._storage*p

    def _stress(self, strain, p, temperature, *, trial):
        mean = self._bulk*(ufl.tr(strain)-3.*self._thermal*temperature)
        dev = ufl.dev(strain)
        if self._plastic is not None:
            dev -= self._plastic.function
        s = 2.*self._shear*dev
        if self._plastic is not None and trial:
            projected = self._law.return_deviator(s, self._effective+mean)
            self._next = self._plastic.function + (s-projected)/(2.*self._shear)
            self._strength = self._law.strength(self._effective+mean)
            s = projected
        return s + (mean-self._alpha*p)*ufl.Identity(3)

    def undrained(self, *, loads=None, temperature_change=None):
        """Residual at zero change of fluid content, without Darcy transport."""
        if self._mode is not None:
            raise ValueError("Build one undrained residual; update live loads and temperature.")
        if temperature_change is None:
            if self._thermal or self._fluid:
                raise ValueError("Provide a prescribed temperature change for thermal coupling.")
            temp = 0.
        else:
            temp = fields.unwrap(temperature_change)
            if (getattr(temp, "ufl_shape", None) != () or not hasattr(temp, "function_space")
                    or temp.function_space.mesh is not self._domain):
                raise ValueError("Use a scalar temperature change field on the same mesh.")
        strain, p = self._kinematics(self._state.value)
        stress = self._stress(strain, p, temp, trial=True)
        storage = self._content(strain, p)-self._fluid*temp
        dx = ufl.Measure("dx", domain=self._domain, metadata={"quadrature_degree": 4})
        residual = self._weight*(ufl.inner(stress, self._virtual)-self._q*storage)*dx
        residual = residual - self._work(loads)
        self._mode, self._temp = "undrained", temp
        if temperature_change is not None:
            self._accepted_temp = temp.copy()
        return OperatorForm("R_biot", residual, "undrained", role="residual", family="biot")

    def consolidation(self, *, dt, mobility, theta=1., loads=None):
        """Elastic isothermal theta step, mobility = permeability / viscosity.

        Dirichlet pressure gives drainage; other sides have zero fluid flux.
        Only the mechanical row is scaled by 1/E, including its load vector.
        Rebuild the operators when changing dt; history stays live.
        """
        if self._mode == "undrained" or self._law or self._thermal or self._fluid:
            raise ValueError("Consolidation requires a separate isothermal elastic Biot state.")
        if (not np.isfinite([dt, mobility, theta]).all() or dt <= 0.
                or mobility <= 0. or not .5 <= theta <= 1.):
            raise ValueError("Require dt, mobility > 0 and theta in [0.5,1].")
        strain, p = self._kinematics(self._state.trial)
        e0, p0 = self._kinematics(self._previous)
        stress = self._stress(strain, p, 0., trial=False)
        def darcy(pressure):
            return dt*mobility*ufl.dot(ufl.grad(pressure), ufl.grad(self._q))

        stiffness = (ufl.inner(stress, self._virtual)/self._young
                     + self._content(strain, p)*self._q + theta*darcy(p))
        previous = self._content(e0, p0)*self._q - (1.-theta)*darcy(p0)
        lhs = self._weight*stiffness*ufl.dx
        rhs = self._weight*previous*ufl.dx + (1./self._young)*self._work(loads)
        self._mode, self._temp = "consolidation", 0.
        return (OperatorForm("K_biot", lhs, "consolidation", role="matrix", family="biot"),
                OperatorForm("F_biot", rhs, "loading_and_storage", role="vector", family="biot"))

    @contextmanager
    def increment(self):
        """Publish the new u,p and plastic history only after a successful solve.

        Exceptions roll back the primary fields. Prescribed loads/temperatures
        are external controls; set them again before retrying a rejected step.
        """
        if self._active or self._mode is None:
            raise RuntimeError("Build a Biot operator first; increments cannot nest.")
        self._active = True
        try:
            yield
            if not np.isfinite(self._state.value.x.array).all():
                raise ValueError("Nonfinite primary field in Biot increment.")
            if self._accepted_temp is not None and not np.isfinite(self._temp.x.array).all():
                raise ValueError("Nonfinite prescribed temperature in Biot increment.")
            if self._plastic is not None:
                f = self._plastic
                if self._law.pressure_slope and f.evaluate_owned(self._strength).min() <= 0.:
                    raise ValueError("Drucker-Prager apex reached; no admissible smooth return.")
                updated = f.evaluate_owned(self._next)
                if not np.isfinite(updated).all():
                    raise ValueError("Nonfinite plastic strain.")
                f.assign(updated)
            self._previous.x.array[:] = self._state.value.x.array
            if self._accepted_temp is not None:
                self._accepted_temp.x.array[:] = self._temp.x.array
            self._accepted = True
        except BaseException:
            self._state.assign_from(self._previous)
            raise
        finally:
            self._active = False

    def total_stress(self):
        """Total Cauchy stress at integration points after an accepted increment."""
        if self._active or not self._accepted:
            raise RuntimeError("Request stress only after an accepted increment.")
        strain, p = self._kinematics(self._previous)
        temp = 0. if self._accepted_temp is None else self._accepted_temp
        stress = self._stress(strain, p, temp, trial=False)+self._initial*ufl.Identity(3)
        field = self._tensor("TotalStress")
        field.assign(field.evaluate_owned(stress))
        return field
