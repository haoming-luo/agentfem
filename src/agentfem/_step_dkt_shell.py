# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Proportional reference loading of a small-rotation DKT section."""

import numpy as np
import ufl
from dolfinx import fem

from . import amplitudes, constraints, loads, operators, results, solvers, steps
from .backends import _dual
from .backends._free_newton import check_free_policy, solve_free_newton
from .backends._serial_factor import factorize
from .diagnostics import ComputationalFailure
from ._step_plastic_shell import ShellLoadStep


def _reference_force(model, shell):
    test = ufl.TestFunction(shell.state.function_space)
    translation, _ = ufl.split(test)
    terms = []
    for load in model.loads:
        reason = loads._shell_load_rejection(load, model.domain)
        if reason:
            raise ValueError(reason)
        terms.append(load.form(test if isinstance(load, loads.ShellEdgeMoment) else translation))
    if not terms:
        return np.zeros_like(shell.state.x.array)
    vector = operators.assemble_vector(sum(terms))
    try:
        return _dual.owned(vector).copy()
    finally:
        _dual.release(vector)


def _supports(shell, assets):
    W = shell.state.function_space
    prescribed = np.zeros_like(shell.state.x.array)
    blocked = np.zeros_like(prescribed, dtype=bool)
    groups = {}
    for asset in assets:
        if not isinstance(asset, constraints.DirichletConstraint):
            raise TypeError("Use fixed shell constraints and one proportional step amplitude.")
        bc = asset.bc
        if not W._cpp_object.contains(bc.function_space):
            raise ValueError("Constraint belongs to another shell.")
        ids = bc.dof_indices()[0]
        if not len(ids) or asset.name in groups:
            raise ValueError("Shell supports need populated DOFs and distinct names.")
        if blocked[ids].any():
            shared = ids[blocked[ids]][0]
            owner = next(name for name, dofs in groups.items() if shared in dofs)
            raise ValueError(
                f"DKT supports {owner!r} and {asset.name!r} overlap at DOF {shared}. "
                "Assign each reaction DOF to one support only."
            )
        bc.set(prescribed)
        blocked[ids] = True
        groups[asset.name] = ids.copy()
    # The kinematic drill lock is not a second user support.
    if np.any(prescribed[shell.drilling]):
        raise ValueError("DKT does not allow nonzero drilling rotation.")
    blocked[shell.drilling] = True
    return np.flatnonzero(~blocked), prescribed, groups


class DKTLoadStep:
    """One reference load stage; unloading can be part of its amplitude."""

    def __init__(self, model, request):
        self.model = model
        self.shell = shell = request.target
        if (model.domain is not shell.domain or len(model.materials) != 1
                or model.materials[0].item is not shell.material
                or model.materials[0].region is not None or model.boundary_models or model.eigenstrains
                or any(request.option(key) is not None for key in ("K","F"))):
            raise ValueError("DKT requires its original material and mesh, without contact, K/F or eigenstrain.")
        self.name = request.option("name") or "dkt_shell"
        self.output = request.option("output")
        ShellLoadStep._check_output(self.output)
        self.solver = request.option("solver_options") or solvers.newton()
        check_free_policy(self.solver)
        self.incrementation = steps.normalize(request.option("incrementation"))
        self.amplitude = amplitudes.as_amplitude(request.option("amplitude"))
        self.duration = float(request.option("duration"))
        if not np.isfinite(self.duration) or self.duration <= 0 or self.amplitude(0.) != 0.:
            raise ValueError("DKT requires positive duration and zero initial amplitude.")
        selected = request.option("constraints")
        self._support_assets = constraints.constraint_assets(
            model.constraints if selected is None else selected)
        self.free, self.prescribed, self.groups = _supports(shell, self._support_assets)
        self.force = _reference_force(model, shell)
        if (not np.isfinite(self.force).all() or not np.isfinite(self.prescribed).all()
                or np.any(self.force[shell.drilling]) or not (np.any(self.force) or np.any(self.prescribed))):
            raise ValueError("Apply finite prescribed motion or dead load without a drilling component.")
        self.scale = fem.Constant(shell.domain, 0.)
        self._history = []

    def summary(self):
        return dict(name=self.name, kind="plastic_shell_load", interpolation="DKT",
                    kinematics="small_rotation", thickness=self.shell.thickness,
                    material=self.shell.material.as_dict(),
                    integration="edge midpoints / " + ("Simpson" if self.shell.thickness_rule == "simpson"
                                                        else self.shell.thickness_rule),
                    thickness_rule=self.shell.thickness_rule, layers=len(self.shell.z),
                    local_gradients=self.shell.local_gradients,
                    section_positions=self.shell.z.tolist(), section_weights=self.shell.weights.tolist(),
                    duration=self.duration, amplitude=self.amplitude.summary(),
                    incrementation=self.incrementation.summary())

    def _increment(self, force, fixed, *, time, dt, options):
        shell = self.shell
        factor = float(self.scale.value)

        def assemble(x, tail=None):
            internal, K, trial = shell.assemble(x, tail=tail)
            residual = internal - factor*force
            return residual, K, (trial, residual, tail)

        # Keep the distributed elastic lift for reversals; use a continuation
        # predictor along an already yielded proportional loading branch.
        delta = factor - self._factor
        initial = self._accepted + delta*(self._slope if delta*self._delta > 0 else self._lift)
        initial[fixed] = factor*self.prescribed[fixed]
        x, attempt = solve_free_newton(options, initial=initial, free=self.free, assemble=assemble,
                                       compensated=shell.local_gradients)
        if not attempt.converged:
            raise ComputationalFailure(dict(code="AF-SHELL-NONLINEAR-DIVERGENCE",
                stage="nonlinear_solve", time=time, iterations=attempt.iterations,
                residual_norm=attempt.residual_norm, reason=attempt.rejection_reason,
                suggestions=["Check restraints and reduce the load increment."]),
                f"DKT increment rejected at {time:g}: {attempt.rejection_reason}")
        trial, residual, tail = attempt.payload
        if delta:
            self._slope = (x-self._accepted)/delta
        self._delta, self._factor, self._accepted = delta, factor, x
        shell.commit(x, trial, time, tail=tail)
        self._history.append([time, factor, attempt.iterations, attempt.residual_norm,
                              *(residual[i].sum() for i in self.groups.values())])
        return attempt.iterations

    def solve(self, *, accepted=None):
        shell, f = self.shell, self.free
        if shell.accepted_increment or np.any(shell.state.x.array):
            raise ValueError("Start DKT with a fresh shell; prescribe the path in one amplitude.")
        self._accepted = shell.state.x.array.copy()
        self._lift = self.prescribed.copy()
        self._delta = self._factor = 0.
        if len(f):
            _, K, _ = shell.assemble(self._accepted)
            self._lift[f] = factorize(K[f][:,f]).solve((self.force-K@self.prescribed)[f])
        fixed = np.setdiff1d(np.arange(self._lift.size), f)
        shell.solve_load_path(self.force, fixed, coefficient=self.scale, amplitude=self.amplitude,
                              duration=self.duration, incrementation=self.incrementation,
                              options=self.solver, increment_solver=self._increment, accepted=accepted)
        return shell.state

    def reaction(self, constraint):
        """Return the last accepted reaction for one support component used by this step."""
        assets = constraints.constraint_assets(constraint)
        if len(assets) == 1 and self._history:
            for column, active in enumerate(self._support_assets, start=4):
                if assets[0] is active:
                    return float(self._history[-1][column])
        raise ValueError("Select one active component of this step after an accepted increment.")

    def solve_result(self, *, output=None, metadata=None, strict_output=False):
        path = self.output if output is None else output
        ShellLoadStep._check_output(path)
        units = self.model.unit_system
        result = results.SimulationResult(self.name)
        if metadata:
            result.metadata.update(metadata)
        result.metadata["step"] = self.summary()
        if path is None:
            self.solve()
            result.add_field("U",self.shell.displacement.collapse(),unit=units.length if units else None)
        else:
            with results.AcceptedFields.shell_series(
                    result,path,length_unit=units.length if units else None) as writer:
                writer(self.shell)
                self.solve(accepted=writer)
        time, factors, iterations, norms, *forces = np.asarray(self._history).T
        result.add_histories(time, {"load_factor":factors, "newton_iterations":iterations,
                                    "free_residual_norm":norms}, abscissa_unit=units.time if units else None)
        for name, values in zip(self.groups,forces):
            result.add_history("reaction_"+name, time, values, abscissa_unit=units.time if units else None)
        return result
