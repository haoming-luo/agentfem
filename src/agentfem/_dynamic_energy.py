# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Accepted force work and energy for explicit dynamics providers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from mpi4py import MPI

from . import fields as field_api, operators
from .backends import _dual

try:
    from ._hex_native import _finite_difference
except ImportError:
    _finite_difference = None


@dataclass
class DynamicEnergyLedger:
    """Accepted-frame external work and mechanical-energy closure.

    Natural-load work and strong prescribed-motion work are integrated with
    the trapezoidal rule between accepted configurations.  The latter uses
    the constrained generalized force ``M a + R``.  A residual may additionally
    publish a transactional prescribed-contact work State and accepted contact
    potential; those provider-owned values enter the same external-work and
    accounted-energy balance. Unsupported MPC and weak constraints remain
    excluded rather than being inferred.
    """

    energy: object
    state: object
    mass: object
    residual: object
    natural_force: object | None = None
    prescribed: tuple[object, ...] = ()
    _previous_displacement: np.ndarray | None = None
    _previous_natural_force: np.ndarray | None = None
    _previous_prescribed_force: np.ndarray | None = None
    _natural_work: float = 0.0
    _prescribed_work: float = 0.0
    _initial_accounted_energy: float | None = None
    accepts_accepted_residual: bool = True

    def _history_units(self, units):
        """Labels for accepted ledger channels; never infer units from a suffix."""
        energies = (
            "natural_load_work", "prescribed_motion_work", "contact_motion_work",
            "external_work", "contact_potential_energy", "contact_friction_dissipation",
            "contact_separation_release", "initial_accounted_energy",
            "total_accounted_energy", "energy_balance_error",
            *getattr(self.energy, "_energy_channels", ()),
        )
        return {**dict.fromkeys(energies, units.energy), "relative_energy_balance_error": "1"}

    def _owned_size(self, displacement) -> int:
        function = field_api.unwrap(displacement)
        dofmap = function.function_space.dofmap
        return int(dofmap.index_map.size_local * dofmap.index_map_bs)

    def _assemble_owned(self, operator, displacement) -> np.ndarray:
        owned = self._owned_size(displacement)
        if operator is None:
            return np.zeros(owned, dtype=float)
        vector = operators.assemble_vector(operator)
        try:
            return np.asarray(_dual.owned(vector)[:owned], dtype=float).copy()
        finally:
            _dual.release(vector)

    def _prescribed_dofs(self, displacement) -> np.ndarray:
        from . import constraints as constraint_api

        owned = self._owned_size(displacement)
        selected = []
        unsupported = []
        for item in constraint_api.dirichlet_constraints(self.prescribed):
            bc = getattr(item, "bc", None)
            if bc is None:
                unsupported.append(type(item).__name__)
                continue
            indices, first_ghost = bc.dof_indices()
            selected.extend(
                int(value)
                for value in np.asarray(indices[:first_ghost], dtype=np.int64)
                if int(value) < owned
            )
        if unsupported:
            raise NotImplementedError(
                "Dynamic prescribed-motion work requires inspectable strong "
                f"Dirichlet constraints; unsupported={tuple(unsupported)}."
            )
        return (
            np.empty(0, dtype=np.int64)
            if not selected
            else np.unique(np.asarray(selected, dtype=np.int64))
        )

    def _sample(self, displacement, acceleration, *, residual_owned=None):
        function = field_api.unwrap(displacement)
        acceleration_function = field_api.unwrap(acceleration)
        owned = self._owned_size(displacement)
        current = np.asarray(function.x.array[:owned], dtype=float).copy()
        # An absent endpoint force is exactly zero. Keep the distinction
        # from an assembled force (even one whose current values are zero).
        natural = (None if self.natural_force is None else
                   self._assemble_owned(self.natural_force, displacement))
        prescribed_force = None
        constrained = self._prescribed_dofs(displacement)
        # Residual assembly is collective even on ranks with no constrained
        # DOFs. A rank-local branch here can hang the initial/restart sample.
        comm = function.function_space.mesh.comm
        has_constraints = bool(constrained.size)
        if comm.size > 1:
            has_constraints = comm.allreduce(has_constraints, op=MPI.LOR)
        if has_constraints:
            if residual_owned is None:
                accepted = getattr(self.residual, "assemble_accepted_vector", None)
                if callable(accepted):
                    vector = accepted()
                    try:
                        residual = np.asarray(_dual.owned(vector)[:owned], dtype=float).copy()
                    finally:
                        _dual.release(vector)
                else:
                    try:
                        residual = self._assemble_owned(self.residual, displacement)
                    finally:
                        if hasattr(self.residual, "rollback"):
                            self.residual.rollback()
            else:
                residual = np.asarray(residual_owned, dtype=float)
                if residual.shape != (owned,):
                    raise ValueError(
                        "Accepted residual cache does not match the owned "
                        "displacement layout."
                    )
            diagonal = np.asarray(
                self.mass.mass if hasattr(self.mass, "mass") else self.mass,
                dtype=float,
            )[:owned]
            inertia = np.broadcast_to(diagonal, (owned,))[constrained] * np.asarray(
                acceleration_function.x.array[:owned], dtype=float
            )[constrained]
            prescribed_force = np.zeros(owned, dtype=float)
            prescribed_force[constrained] = (
                residual[constrained] + inertia
            )
        return current, natural, prescribed_force

    def _contact_terms(self) -> tuple[dict[str, object], ...]:
        provider = getattr(self.residual, "contact_energy_evidence", None)
        return tuple(provider()) if callable(provider) else ()

    @staticmethod
    def _endpoint_work(displacement, previous, current, increment, zero_work) -> float:
        """Trapezoidal work; retain the nonzero end on load entry or exit."""
        function = field_api.unwrap(displacement)
        if previous is None or current is None:
            force = current if previous is None else previous
        else:
            force = previous + current
        local = zero_work if force is None else float(np.dot(force, increment))
        # Ranks without a local load must participate in the same reductions.
        return 0.5 * float(function.function_space.mesh.comm.allreduce(local, op=MPI.SUM))

    @staticmethod
    def _accounted(values: dict[str, float]) -> float:
        if "accounted_internal_kinetic_energy" in values:
            return float(values["accounted_internal_kinetic_energy"])
        return float(values["total_mechanical_energy"])

    def restore(self, history_record: dict[str, float]) -> None:
        required = {
            "natural_load_work",
            "prescribed_motion_work",
            "initial_accounted_energy",
        }
        if hasattr(self.mass, "energy_input"):
            required.add("numerical_inertia_energy_input")
        missing = sorted(required.difference(history_record))
        if missing:
            raise ValueError(
                "Dynamic energy restart lacks channels: " + ", ".join(missing)
            )
        if hasattr(self.mass, "energy_input") and not np.isclose(
            history_record["numerical_inertia_energy_input"],
            self.mass.energy_input, rtol=1e-12, atol=0.0,
        ):
            raise ValueError("Dynamic energy history and restored numerical inertia State differ.")
        contact_terms = self._contact_terms()
        if any(bool(item["moving"]) for item in contact_terms):
            if "contact_motion_work" not in history_record:
                raise ValueError(
                    "Dynamic energy restart lacks contact_motion_work for a "
                    "moving-contact residual."
                )
            restored_work = float(history_record["contact_motion_work"])
            provider_work = sum(
                float(item["contact_motion_work"]) for item in contact_terms
            )
            if not np.isclose(
                restored_work,
                provider_work,
                rtol=1.0e-12,
                atol=1.0e-14,
            ):
                raise ValueError(
                    "Dynamic energy history and restored contact work State differ."
                )
        if any(float(item.get("contact_friction_dissipation", 0.0)) > 0.0 for item in contact_terms):
            if "contact_friction_dissipation" not in history_record:
                raise ValueError(
                    "Dynamic energy restart lacks contact_friction_dissipation."
                )
        if any(float(item.get("contact_separation_release", 0.0)) > 0.0 for item in contact_terms):
            if "contact_separation_release" not in history_record:
                raise ValueError(
                    "Dynamic energy restart lacks contact_separation_release."
                )
        if hasattr(self.energy, "restore"):
            self.energy.restore(history_record)
        self._natural_work = float(history_record["natural_load_work"])
        self._prescribed_work = float(history_record["prescribed_motion_work"])
        self._initial_accounted_energy = float(
            history_record["initial_accounted_energy"]
        )
        (
            self._previous_displacement,
            self._previous_natural_force,
            self._previous_prescribed_force,
        ) = self._sample(self.state.u, self.state.a)

    def advance(
        self,
        *,
        displacement,
        velocity=None,
        residual_owned=None,
    ) -> dict[str, float]:
        """Advance accepted-increment work without assembling an energy snapshot.

        External work is path dependent and therefore consumes every accepted
        increment.  Bulk strain and kinetic energies are state functions and
        only need evaluation when a history frame is retained.  Keeping these
        two responsibilities separate preserves cadence-independent work while
        avoiding repeated finite-element energy assembly between saved frames.
        """

        current, natural, prescribed_force = self._sample(
            displacement,
            self.state.a,
            residual_owned=residual_owned,
        )
        if self._previous_displacement is not None:
            previous = self._previous_displacement
            unloaded = (natural is None and prescribed_force is None
                        and self._previous_natural_force is None
                        and self._previous_prescribed_force is None)
            # A genuinely absent force needs no local dot product. Do not
            # skip either collective, or hide exceptional NumPy arithmetic.
            if (unloaded and _finite_difference is not None and current.size >= 4096
                    and previous.shape == current.shape and previous.dtype == np.float64
                    and previous.flags.aligned and previous.flags.c_contiguous
                    and _finite_difference(current, previous)):
                increment, zero_work = None, 0.0
            else:
                increment = current - previous
                zero_work = 0.0 if np.isfinite(increment).all() else np.nan
            self._natural_work += self._endpoint_work(
                displacement, self._previous_natural_force, natural, increment, zero_work,
            )
            self._prescribed_work += self._endpoint_work(
                displacement, self._previous_prescribed_force, prescribed_force, increment, zero_work,
            )
        self._previous_displacement = current
        self._previous_natural_force = natural
        self._previous_prescribed_force = prescribed_force
        contact_terms = self._contact_terms()
        contact_work = sum(
            float(item["contact_motion_work"]) for item in contact_terms
        )
        external = self._natural_work + self._prescribed_work + contact_work
        values = {
            "natural_load_work": self._natural_work,
            "prescribed_motion_work": self._prescribed_work,
            "external_work": external,
        }
        if any(bool(item["moving"]) for item in contact_terms):
            values["contact_motion_work"] = contact_work
        return values

    def evaluate(
        self,
        *,
        displacement,
        velocity,
        residual_owned=None,
    ) -> dict[str, float]:
        values = self.energy.evaluate(
            displacement=displacement,
            velocity=velocity,
        )
        contact_terms = self._contact_terms()
        if contact_terms:
            contact_potential = sum(
                float(item["contact_potential_energy"]) for item in contact_terms
            )
            friction_dissipation = sum(
                float(item.get("contact_friction_dissipation", 0.0))
                for item in contact_terms
            )
            separation_release = sum(
                float(item.get("contact_separation_release", 0.0))
                for item in contact_terms
            )
            values["contact_potential_energy"] = contact_potential
            if friction_dissipation or any(
                "contact_friction_dissipation" in item for item in contact_terms
            ):
                values["contact_friction_dissipation"] = friction_dissipation
            if separation_release or any(
                "contact_separation_release" in item for item in contact_terms
            ):
                values["contact_separation_release"] = separation_release
            values["accounted_internal_kinetic_energy"] = (
                self._accounted(values)
                + contact_potential
                + friction_dissipation
                + separation_release
            )
        work = self.advance(
            displacement=displacement,
            velocity=velocity,
            residual_owned=residual_owned,
        )
        accounted = self._accounted(values)
        if self._initial_accounted_energy is None:
            self._initial_accounted_energy = accounted
        external = work["external_work"]
        numerical_input = float(values.get("numerical_inertia_energy_input", 0.0))
        if not np.isfinite(numerical_input) or numerical_input < 0:
            raise ValueError("Numerical inertia energy input must be finite and nonnegative.")
        balance = self._initial_accounted_energy + external + numerical_input - accounted
        scale = max(
            abs(self._initial_accounted_energy),
            abs(external),
            abs(numerical_input),
            abs(accounted),
            np.finfo(float).eps,
        )
        values.update(work)
        values.update(
            {
                "initial_accounted_energy": self._initial_accounted_energy,
                "total_accounted_energy": accounted,
                "energy_balance_error": balance,
                "relative_energy_balance_error": abs(balance) / scale,
            }
        )
        return values
