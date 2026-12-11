# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Proportional reference-edge loading on a history-bearing shell section."""

import math

import ufl
from dolfinx import fem

from . import amplitudes, constraints, loads, solvers, steps


class ShellLoadStep:
    def __init__(self, model, request):
        shell = request.target
        if (model.domain is not shell.section.domain or len(model.materials) != 1
                or model.materials[0].item is not shell.section.material
                or model.materials[0].region is not None):
            raise ValueError("Shell step requires its assembly's mesh and whole-domain material.")
        if model.eigenstrains or model.boundary_models or model.study.assumption != "shell":
            raise ValueError("This shell load step accepts reference-edge loads and fixed supports only.")
        if any(request.option(key) is not None for key in ("K", "F")):
            raise ValueError("Shell load steps assemble registered loads and section stiffness.")
        selected = request.option("constraints")
        assets = tuple(constraints.constraint_assets(model.constraints if selected is None else selected))
        if any(not isinstance(a, constraints.DirichletConstraint) for a in assets):
            raise TypeError("Shell load step supports fixed Dirichlet constraints only.")
        self.bcs = [a.bc for a in assets]
        # DOLFINx boundary conditions expose the underlying C++ subspace.
        if any(not shell.state.function_space._cpp_object.contains(bc.function_space) for bc in self.bcs):
            raise ValueError("Shell constraints must act on this shell's degrees of freedom.")
        self.amplitude = amplitudes.as_amplitude(request.option("amplitude"))
        self.incrementation = steps.normalize(request.option("incrementation"))
        self.duration = float(request.option("duration"))
        if not math.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("Expected positive finite shell stage duration.")
        opts = request.option("solver_options") or solvers.NonlinearSolverOptions()
        if not isinstance(opts, solvers.NonlinearSolverOptions):
            raise TypeError("Shell step requires NonlinearSolverOptions.")
        self.options = opts.petsc_options()
        # Inspect the convergence reason in the assembly: an ordinary divergent
        # SNES must take the typed cutback path, not escape as a PETSc exception.
        self.options["snes_error_if_not_converged"] = False
        test = ufl.TestFunction(shell.state.function_space)
        translation, _ = ufl.split(test)
        terms = []
        for load in model.loads:
            if not isinstance(load, (loads.ShellEdgeMoment, loads.BoundaryLoad)):
                raise TypeError("Expected an edge moment or reference edge traction with one stage amplitude.")
            if getattr(load.location, "domain", None) is not model.domain:
                raise ValueError("Shell edge load belongs to a different mesh or has no edge location.")
            if isinstance(load, loads.BoundaryLoad) and (
                    load.measure.integral_type() != "exterior_facet" or load.value.ufl_shape != (3,)):
                raise ValueError("Shell edge tractions require a boundary measure and three global components.")
            terms.append(load.form(test if isinstance(load, loads.ShellEdgeMoment) else translation))
        if not terms:
            raise ValueError("Activate a shell edge load; use a decreasing amplitude for unloading.")
        self.shell = shell
        self.name = request.option("name") or "shell_load"
        self.load_names = tuple(load.name for load in model.loads)
        self.scale = fem.Constant(model.domain, float(self.amplitude(0.)))
        self.work = self.scale * sum(terms)

    def summary(self):
        return {"name": self.name, "kind": "plastic_shell_reference_edge_load",
                "loads": self.load_names, "duration": self.duration,
                "amplitude": self.amplitude.summary(), "incrementation": self.incrementation.summary()}

    def solve(self, *, accepted=None):
        self.shell.solve_load_path(self.work, self.bcs, coefficient=self.scale,
            amplitude=self.amplitude, incrementation=self.incrementation, duration=self.duration,
            options=self.options, accepted=accepted)
        return self.shell.state
