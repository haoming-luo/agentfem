# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Heat participant for the existing creep increment transaction.

Trial creep dissipation and explicitly admitted reversible work supply heat.
Newton, cutback, physical time,
constitutive acceptance and result publication remain owned by ImplicitCreepStep.
"""

from copy import deepcopy
from dataclasses import replace
import json
from math import isfinite

import numpy as np
import ufl
import dolfinx
from dolfinx import fem

from ..backends._compiled_forms import compile_integral
from ..backends._cudss import uses_cuda

from .. import operators, solvers
from ..constitutive.creep import IsotropicCreepMaterial, PowerLawCreep
from ..constitutive.quadrature import QuadratureField
from ..materials.properties import ThermoElasticIsotropicProperties
from ..operators.identity import _coupled_input_identity
from ..time._staggered import StaggeredFieldIteration, solve_linear_participant


def heat_scope_rejection(material, domain, units, temperature, coupling_options=None):
    """Shared admission for capability inspection and actual construction."""
    if (domain.comm.size != 1 or domain.geometry.dim != 3
            or not isinstance(material, IsotropicCreepMaterial)
            or not isinstance(material.creep, PowerLawCreep)
            or not isinstance(material.elastic, ThermoElasticIsotropicProperties)):
        return "Creep heat requires serial 3D homogeneous power-law creep with constant thermoelastic properties."
    if (material.elastic.thermal_expansion != 0.
            and dict(coupling_options or {}).get("heat_capacity_basis") != "constant_stress"):
        return ("Creep heat requires zero thermal expansion unless coupling_options declares "
                "heat_capacity_basis='constant_stress' for reversible thermal work.")
    if units is None or (units.length, units.mass, units.time, units.temperature) != ("m", "kg", "s", "K"):
        return "Creep heat requires explicit units.si() and kelvin temperature."
    if (not hasattr(temperature, "test") or temperature.space.mesh is not domain
            or temperature.value.ufl_shape != ()):
        return "Creep heat temperature must be a scalar unknown on the mechanical mesh."
    if temperature.space.element.basix_element.discontinuous:
        return "Creep heat requires a continuous temperature space."
    return None


def _heat_forms(target, old, power, dt, capacity, conductivity, measure):
    """Backward Euler on temperature increments, using the material-point measure."""
    domain = target.space.mesh
    c = fem.Constant(domain, float(capacity))
    k = fem.Constant(domain, float(conductivity))
    C = operators.heat_capacity_operator(target, c, measure=measure)
    K = operators.heat_conduction_operator(target, k, measure=measure)
    source = operators.heat_source_vector(power, target, measure=measure)
    t, v = target.value, target.test
    return {
        "matrix": (C / dt + K).expression,
        "rhs": source.expression - k * ufl.inner(ufl.grad(old), ufl.grad(v)) * measure,
        "residual": (c * (t-old) / dt * v + k * ufl.inner(ufl.grad(t), ufl.grad(v))
                     - power * v) * measure,
        "storage": c * (t-old) * measure,
        "content": c * t * measure,
    }


class CreepHeatCoupling:
    def __init__(self, step):
        self.step = step
        domain = step.state.domain
        material = step.material
        self.fraction = float(step.heat_fraction)
        if not isfinite(self.fraction) or not 0. <= self.fraction <= 1.:
            raise ValueError("heat_fraction must be finite and between zero and one.")
        units = step.unit_system
        self.target = step.temperature
        rejection = heat_scope_rejection(material, domain, units, self.target, step.coupling_options)
        if rejection:
            raise ValueError(rejection)
        self.temperature = self.target.value
        self._validate_temperature(self.temperature.x.array)
        assets = tuple(step.thermal_constraints)
        if any(hasattr(item, "amplitude") or hasattr(item, "update") for item in assets):
            raise ValueError("Creep heat currently requires constant thermal boundaries.")
        self.bcs = tuple(getattr(item, "bc", item) for item in assets)
        self._boundary_values = []
        for bc in self.bcs:
            if not isinstance(bc, fem.DirichletBC) or not self.target.space._cpp_object.contains(bc.function_space):
                raise ValueError("Thermal boundary must belong to the temperature space.")
            prescribed = self.temperature.x.array.copy()
            bc.set(prescribed)
            if not np.allclose(prescribed, self.temperature.x.array, rtol=0., atol=1.e-10):
                raise ValueError("Initial temperature does not match its thermal boundary.")
            dofs = bc.dof_indices()[0]
            self._boundary_values.append((dofs, prescribed[dofs].copy()))
        self.policy = {"rtol": 1.e-12, "temperature_atol": 1.e-10,
                       "displacement_atol": 1.e-13, "max_iterations": 80,
                       "relaxation": 1.0}
        supplied = dict(step.coupling_options or {})
        basis = supplied.pop("heat_capacity_basis", None)
        if basis not in (None, "constant_stress"):
            raise ValueError("Creep heat supports heat_capacity_basis='constant_stress'.")
        if set(supplied) - set(self.policy):
            raise ValueError(f"Unknown coupling options: {sorted(set(supplied)-set(self.policy))}")
        self.policy.update(supplied)
        for key in ("rtol", "temperature_atol", "displacement_atol"):
            if not isfinite(self.policy[key]) or self.policy[key] <= 0.:
                raise ValueError("Coupling tolerances must be positive and finite.")
        if (type(self.policy["max_iterations"]) is not int or self.policy["max_iterations"] < 1
                or not isfinite(self.policy["relaxation"]) or not 0. < self.policy["relaxation"] <= 1.):
            raise ValueError("Coupling requires positive integer iterations and 0 < relaxation <= 1.")
        self.identity = {
            "kind": "solved_creep_temperature", "heat_fraction": self.fraction,
            "iteration": self.policy,
            "mechanical_boundary_histories": [item.summary() for item in step.time_dependent_constraints],
            "inputs": _coupled_input_identity(
                (("temperature", self.temperature, assets),
                 ("displacement", step.solution, step.bcs)),
                {"mechanical": None if step.external_force is None else step.external_force.expression},
                material=material, unit_system=units),
        }
        self.alpha = float(material.elastic.thermal_expansion)
        self.bulk = float(material.elastic.young/(3.*(1.-2.*material.elastic.poisson)))
        if self.alpha:
            self.identity["reversible_heat"] = {
                "equation": "endpoint_stress_rate_v1", "heat_capacity_basis": "constant_stress"}
        self.old = self.temperature.copy()
        self.increment = fem.Function(self.target.space)
        self.source = QuadratureField.create(domain, name="CREEP_HEAT_POWER",
            degree=step.state.degree, scheme=step.state.scheme, value_shape=())
        self.source.assign(np.zeros_like(self.source.values))
        self.reversible_source = None
        if self.alpha:
            self.reversible_source = QuadratureField.create(domain, name="REVERSIBLE_HEAT_POWER",
                degree=step.state.degree, scheme=step.state.scheme, value_shape=())
            self.reversible_source.assign(np.zeros_like(self.source.values))
        self.dt = fem.Constant(domain, 1.0)
        self.capacity = float(material.elastic.volumetric_heat_capacity)
        if not isfinite(self.capacity) or self.capacity <= 0.:
            raise ValueError("Creep heat requires positive volumetric heat capacity.")
        self._validate_capacity(self.temperature.x.array)
        # Quadrature source uses exactly the constitutive measure, not a
        # recovered/smoothed cell field. Other heat terms share that measure.
        measure = step.state.measure
        total_power = self.source.function
        if self.reversible_source is not None:
            total_power = total_power + self.reversible_source.function
        forms = _heat_forms(self.target, self.old, total_power, self.dt, self.capacity,
                            material.elastic.conductivity, measure)
        # The catalog builder also imports this module in a no-PETSc context.
        # Bind the runtime at construction, retaining UFL for serial factors.
        self._operators = forms["matrix"], forms["rhs"]
        self._petsc_forms = ((fem.form(forms["matrix"]), fem.form(forms["rhs"]))
                             if dolfinx.has_petsc else None)
        space = self.target.space
        self.increment_bcs = tuple(fem.dirichletbc(0., bc.dof_indices()[0], space) for bc in self.bcs)
        self.residual_form = compile_integral(forms["residual"], space)
        self.storage_form = compile_integral(forms["storage"], space)
        self.absolute_heat_content_form = compile_integral(forms["content"], space)
        self.power_form = compile_integral(self.source.function*measure, space)
        self.reversible_power_form = (None if self.reversible_source is None else
            compile_integral(self.reversible_source.function*measure, space))
        self._iteration = StaggeredFieldIteration({"displacement": step.solution, "temperature": self.temperature})
        self._solver = None
        self._prepared_dt = None
        self._prepared_options = None
        self.history = []
        self._pending = None

    @staticmethod
    def _validate_temperature(values):
        if np.iscomplexobj(values) or not np.all(np.isfinite(values)) or np.any(values <= 0.):
            raise ValueError("Coupled temperature must be real, finite and positive in kelvin.")

    def _validate_capacity(self, values):
        if self.alpha and np.any(self.capacity-9.*self.bulk*self.alpha**2*np.asarray(values) <= 0.):
            raise ValueError("Constant-stress heat capacity implies nonpositive constant-strain capacity at this temperature.")

    def snapshot(self, *, full=False):
        saved = (self.temperature.x.array.copy(), self.old.x.array.copy(),
                self.source.values.copy(), list(self.history) if full else len(self.history), deepcopy(self._pending))
        return saved if self.reversible_source is None else (*saved, self.reversible_source.values.copy())

    def restore(self, saved):
        temperature, old, source, history, pending = saved[:5]
        self.temperature.x.array[:] = temperature
        self.temperature.x.scatter_forward()
        self.old.x.array[:] = old
        self.old.x.scatter_forward()
        self.source.assign(source)
        if self.reversible_source is not None:
            self.reversible_source.assign(saved[5])
        if isinstance(history, int):
            del self.history[history:]
        else:
            self.history[:] = history
        self._pending = pending

    def close(self):
        if self._solver is not None:
            self._solver.close()
            self._solver = None
        self._prepared_dt = None
        self._prepared_options = None

    def solve_increment(self, **kwargs):
        step = self.step
        dt = kwargs["end_time"] - kwargs["start_time"]
        # The increment matrix uses homogeneous thermal corrections. A mutable
        # Constant must not silently turn the admitted fixed support into a
        # time-dependent boundary that this route does not assemble.
        if self.bcs:
            prescribed = self.temperature.x.array.copy()
            for bc, (dofs, expected) in zip(self.bcs, self._boundary_values, strict=True):
                bc.set(prescribed)
                if not np.array_equal(prescribed[dofs], expected):
                    raise ValueError("Creep heat requires unchanged thermal boundary values.")
        self.old.x.array[:] = self.temperature.x.array
        self.old.x.scatter_forward()
        if (self._prepared_dt != dt
                or self._prepared_options != step.solver_options.linear_solver):
            self.close()
            self.dt.value = dt
            if self._petsc_forms is not None and not uses_cuda(step.solver_options.linear_solver):
                self._solver = solvers.prepare_linear_problem(
                    *self._petsc_forms, self.increment, bcs=self.increment_bcs,
                    options=step.solver_options.linear_solver)
            else:
                from ..backends._newton import _check_options
                from ..backends._serial_linear import PreparedSerialLinear
                _check_options(step.solver_options)
                self._solver = PreparedSerialLinear(
                    *self._operators, self.increment, self.increment_bcs,
                    package=step.solver_options.linear_solver.factor_solver_type)
            self._prepared_dt = dt
            self._prepared_options = step.solver_options.linear_solver
        latest = None
        old_stress = step.state.stress.values.copy() if self.alpha else None
        record = None

        class MechanicalRejection(Exception):
            pass

        def mechanics():
            nonlocal latest
            self._validate_temperature(self.temperature.x.array)
            self._validate_capacity(self.temperature.x.array)
            temperatures = step._temperature_values() if self.alpha else None
            if temperatures is not None:
                self._validate_temperature(temperatures)
                self._validate_capacity(temperatures)
            latest = step._solve_mechanical_increment(**kwargs)
            if not latest.converged:
                raise MechanicalRejection()
            delta = (step.state.transaction.trial["creep_strain"].values
                     - step.state.creep_strain.values)
            power = self.fraction*np.einsum("nij,nij->n", step.state.stress.values, delta)/dt
            if not np.all(np.isfinite(power)) or np.any(power < 0.):
                raise RuntimeError("Non-finite or negative creep heat power.")
            self.source.assign(power)
            if self.reversible_source is not None:
                reversible = -self.alpha*temperatures*np.trace(
                    step.state.stress.values-old_stress, axis1=1, axis2=2)/dt
                if not np.all(np.isfinite(reversible)):
                    raise RuntimeError("Non-finite reversible heat power.")
                self.reversible_source.assign(reversible)

        def physical_acceptance():
            nonlocal record
            record = self._heat_balance(dt)
            return (record["heat_balance_relative"] <= 1.e-8
                    and record["free_thermal_residual_relative"] <= 1.e-8)

        try:
            # First evaluation seeds heat without advancing committed history.
            mechanics()
            residuals = self._iteration.run((self._solve_heat, mechanics),
                absolute_tolerances={"displacement": self.policy["displacement_atol"],
                                     "temperature": self.policy["temperature_atol"]},
                acceptance=physical_acceptance,
                **{key: self.policy[key] for key in ("rtol", "relaxation", "max_iterations")})
        except MechanicalRejection:
            return latest
        except RuntimeError as exc:
            if "AFM-COUPLING-001" not in str(exc):
                raise
            return replace(latest, converged=False, rejection_reason=str(exc))
        if record is None:
            raise RuntimeError("Missing physical acceptance for the coupled thermal window.")
        self._pending = {"time": kwargs["end_time"], "outer_iterations": len(residuals), **record}
        return latest

    def _solve_heat(self):
        solve_linear_participant(self._solver)
        self.temperature.x.array[:] = self.old.x.array + self.increment.x.array
        self.temperature.x.scatter_forward()

    def _heat_balance(self, dt):
        # The coupling is explicitly serial, so no ghost reduction is needed.
        raw = fem.assemble_vector(self.residual_form).array.copy()
        constrained = np.unique(np.concatenate([bc.dof_indices()[0] for bc in self.bcs])) if self.bcs else np.empty(0, dtype=int)
        free = raw.copy()
        free[constrained] = 0.
        generated = dt*float(fem.assemble_scalar(self.power_form))
        reversible = (0. if self.reversible_power_form is None else
                      dt*float(fem.assemble_scalar(self.reversible_power_form)))
        storage = float(fem.assemble_scalar(self.storage_form))
        outflow = -dt*float(np.sum(raw[constrained]))
        roundoff = 64.*np.finfo(float).eps*abs(float(fem.assemble_scalar(self.absolute_heat_content_form)))
        scale = max(abs(generated), abs(reversible), abs(storage), abs(outflow), roundoff/1.e-8)
        record = {"generated_heat_increment": generated, "thermal_storage_increment": storage,
                "boundary_heat_outflow_increment": outflow,
                "thermal_roundoff_bound": roundoff, "heat_balance_scale": scale,
                "heat_balance_relative": abs(generated+reversible-storage-outflow)/scale,
                "free_thermal_residual_relative": dt*float(np.sum(abs(free)))/scale}
        if self.alpha:
            record["reversible_heat_increment"] = reversible
        return record

    def commit(self, time):
        if self._pending is None or self._pending["time"] != time:
            raise RuntimeError("Missing converged thermal window for joint acceptance.")
        self.history.append(deepcopy(self._pending))
        self.old.x.array[:] = self.temperature.x.array
        self.old.x.scatter_forward()
        self._pending = None

    def checkpoint_payload(self):
        payload = {"coupled_temperature": self.temperature.x.array,
                "coupled_heat_power": self.source.values,
                "coupled_heat_history": json.dumps(self.history)}
        if self.reversible_source is not None:
            payload["coupled_reversible_heat_power"] = self.reversible_source.values
        return payload

    def load_payload(self, data, time):
        values = np.asarray(data["coupled_temperature"])
        self._validate_temperature(values)
        self._validate_capacity(values)
        if values.shape != self.temperature.x.array.shape:
            raise ValueError("Coupled checkpoint temperature layout differs.")
        source = np.asarray(data["coupled_heat_power"])
        if source.shape != self.source.values.shape or not np.all(np.isfinite(source)) or np.any(source < 0.):
            raise ValueError("Coupled checkpoint heat power is invalid.")
        history = json.loads(str(data["coupled_heat_history"]))
        required = {"time", "outer_iterations", "generated_heat_increment", "thermal_storage_increment",
                    "boundary_heat_outflow_increment", "thermal_roundoff_bound", "heat_balance_scale",
                    "heat_balance_relative", "free_thermal_residual_relative"}
        reversible = None
        if self.alpha:
            required.add("reversible_heat_increment")
            reversible = np.asarray(data["coupled_reversible_heat_power"])
            if reversible.shape != source.shape or not np.all(np.isfinite(reversible)):
                raise ValueError("Coupled checkpoint reversible heat power is invalid.")
        if not isinstance(history, list) or any(not isinstance(row, dict) or set(row) != required for row in history):
            raise ValueError("Coupled heat history has an incompatible channel schema.")
        times = [item.end_time for item in self.step.accepted_increments]
        if [row["time"] for row in history] != times or (times[-1] if times else 0.) != time:
            raise ValueError("Coupled heat history must match accepted mechanical time.")
        if any(not all(isfinite(float(value)) for value in row.values()) for row in history):
            raise ValueError("Non-finite coupled heat history.")
        if len(history) != len(self.step.energy_history):
            raise ValueError("Coupled heat history must match accepted mechanical energy.")
        for row, energy in zip(history, self.step.energy_history, strict=True):
            generated = row["generated_heat_increment"]
            scale = row["heat_balance_scale"]
            if (type(row["outer_iterations"]) is not int or row["outer_iterations"] < 1
                    or generated < 0. or row["thermal_roundoff_bound"] <= 0. or scale <= 0.
                    or not 0. <= row["heat_balance_relative"] <= 1.e-8
                    or not 0. <= row["free_thermal_residual_relative"] <= 1.e-8):
                raise ValueError("Coupled heat history contains an invalid accepted window.")
            residual = abs(generated+row.get("reversible_heat_increment", 0.)-
                           row["thermal_storage_increment"]-row["boundary_heat_outflow_increment"])/scale
            if (not np.isclose(residual, row["heat_balance_relative"], rtol=1.e-10, atol=1.e-14)
                    or not np.isclose(generated, self.fraction*energy.creep_dissipation_increment,
                                      rtol=1.e-10, atol=1.e-12)):
                raise ValueError("Coupled heat history disagrees with accepted energy.")
        saved = (values, values, source, history, None)
        self.restore(saved if reversible is None else (*saved, reversible))

    def add_result(self, result):
        from ..results import recover_integration_point_field

        result.add_field("TEMP", self.temperature, unit="K", description="Accepted solved absolute temperature.")
        result.add_field("CREEP_HEAT_POWER", self.source.function, unit="W/m^3",
            location="quadrature_points", sampling=self.source,
            description="Accepted endpoint creep dissipation converted to heat per physical second.")
        recovered = recover_integration_point_field(self.source, name="CREEP_HEAT_POWER_CELL", unit="W/m^3")
        result.add_field(recovered.name, recovered.field, unit=recovered.unit, location=recovered.location,
            processing=recovered.processing, description=recovered.description)
        result.metadata["creep_heat_coupling"] = {"maturity": "experimental", "heat_fraction": self.fraction,
            "source": "beta * endpoint_stress : accepted_creep_increment / dt",
            "thermal_expansion": "zero; reversible thermoelastic heating excluded",
            "heat_balance": "generated = sensible storage + boundary outflow",
            "heat_residual_limit": 1.e-8,
            "heat_residual_scale": "max(abs(generated),abs(storage),abs(outflow),thermal_roundoff_bound/1e-8)",
            "thermal_roundoff_bound": "64*machine_epsilon*integral(rho*c*T)"}
        if self.reversible_source is not None:
            result.add_field("REVERSIBLE_HEAT_POWER", self.reversible_source.function,
                unit="W/m^3", location="quadrature_points", sampling=self.reversible_source,
                description="Signed reversible thermoelastic heat power at the accepted endpoint.")
            recovered = recover_integration_point_field(self.reversible_source,
                name="REVERSIBLE_HEAT_POWER_CELL", unit="W/m^3")
            result.add_field(recovered.name, recovered.field, unit=recovered.unit,
                location=recovered.location, processing=recovered.processing,
                description=recovered.description)
            result.metadata["creep_heat_coupling"].update({
                "thermal_expansion": self.alpha, "heat_capacity_basis": "constant_stress",
                "reversible_source": "-alpha * endpoint_temperature * trace(stress_increment) / dt",
                "heat_balance": "creep heat + reversible heat = sensible storage + boundary outflow",
                "heat_residual_scale": "max(abs(creep_heat),abs(reversible_heat),abs(storage),abs(outflow),thermal_roundoff_bound/1e-8)",
                "mechanical_residual_scope": "mechanical-only channels; excludes thermal strain work, not total thermodynamic balance"})
        if self.history:
            channels = {name: [row[name] for row in self.history] for name in self.history[0] if name != "time"}
            result.add_histories([row["time"] for row in self.history], channels,
                units={name: "J" if name.endswith("_increment") or name in {"heat_balance_scale", "thermal_roundoff_bound"} else "1" for name in channels},
                abscissa_name="time", abscissa_unit="s")
