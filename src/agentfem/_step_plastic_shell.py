# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Proportional reference loading on a history-bearing shell section."""

import math
from os import PathLike

import ufl
from dolfinx import fem

from . import amplitudes, constraints, loads, solvers, steps
from .operators._shell_contact_state import shell_equilibrium, validate_shell_boundaries


class _ShellStage:
    """Common reference loads, spatial tool queries and accepted-field output."""

    def __init__(self, model, request):
        shell = request.target
        self.model = model
        self._output = request.option("output")
        self._check_output(self._output)
        if (model.domain is not shell.section.domain or len(model.materials) != 1
                or model.materials[0].item is not shell.section.material
                or model.materials[0].region is not None):
            raise ValueError("Shell step requires its assembly's mesh and whole-domain material.")
        validate_shell_boundaries(model.boundary_models)
        if model.eigenstrains or model.study.assumption != "shell":
            raise ValueError("Expected shell reference loads, fixed constraints and supported shell contact.")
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
        self.shell = shell
        self.load_names = tuple(load.name for load in model.loads)

    def _bind_work(self, *, dynamic=False):
        model, shell = self.model, self.shell
        test = ufl.TestFunction(shell.state.function_space)
        translation, _ = ufl.split(test)
        terms = []
        for load in model.loads:
            if isinstance(load,loads.ShellFaceTraction):
                if shell._reference_position is not None or load.measure.ufl_domain()!=model.domain.ufl_domain():
                    raise ValueError("Shell face traction requires the same flat reference surface.")
                terms.append(load.form(shell,test))
                continue
            reason = loads._shell_load_rejection(load, model.domain)
            if reason:
                if not isinstance(load, (loads.BodyLoad, loads.ShellEdgeMoment, loads.BoundaryLoad)):
                    raise TypeError(reason)
                raise ValueError(reason)
            if isinstance(load, loads.BodyLoad):
                terms.append(load.form(translation if shell._reference_position is None
                                       else shell._reference_area_ratio*translation))
                continue
            if shell._reference_position is not None:
                from dataclasses import replace
                X = shell._reference_position
                n = ufl.FacetNormal(model.domain)
                # The parameter mesh is in XY. A chart unit tangent is
                # (-ny, nx); its image gives physical length per chart length.
                tangent = -n[1]*X.dx(0) + n[0]*X.dx(1)
                load = replace(load, value=ufl.sqrt(ufl.dot(tangent, tangent))*load.value)
            terms.append(load.form(test if isinstance(load, loads.ShellEdgeMoment) else translation))
        if not dynamic and not terms and not model.boundary_models:
            raise ValueError("Activate a shell load or contact.")
        self.scale = fem.Constant(model.domain, float(self.amplitude(0.)))
        self.reference_work = sum(self.scale*term for term in terms)
        if dynamic:
            from .operators._spatial_shell import SpatialShellEquilibrium
            self._faces = SpatialShellEquilibrium(shell, model.boundary_models, test, None, explicit=True)
        else:
            bindings = shell._contact_history.rows.copy()
            try:
                self._faces = shell_equilibrium(shell,model.boundary_models,test,self.incrementation)
            except Exception:
                shell._contact_history.rows = bindings
                raise
        self.contacts = self._faces.contacts
        self.work = self.reference_work + self._faces.work

    @property
    def tool_travel(self):
        return self._faces.tool_travel

    def contact_resultant(self,name,*,about=(0.,0.,0.)):
        """Force on the shell and its global moment about a physical point."""
        from .results._shell_points import shell_resultant
        return shell_resultant(self._faces,name,about)

    def contact_samples(self,name):
        """Copy the last accepted spatial contact integration points."""
        return self._faces.samples(name)

    def contact_search_diagnostics(self):
        """Triangulated search work on this step, not accepted physics or restart state."""
        diagnostics = {}
        for name, face in self.contacts.items():
            search = getattr(getattr(face, "projector", None), "search", None)
            if search is not None:
                diagnostics[name] = search.diagnostics()
        return diagnostics

    def frozen_contact_load(self,name):
        return self._faces.frozen_contact_load(name)

    def contact_work(self,name):
        """Work on the sheet along the accepted tool path, in model force × length units."""
        return self._faces.contact_work(name)

    @staticmethod
    def _check_output(output):
        if output is not None and not isinstance(output, (str, PathLike)):
            raise TypeError("Shell final-field output expects a file path, not an OutputPlan.")

    def solve_result(self, *, output=None, section_fields=None, metadata=None, strict_output=False):
        """Solve the stage and return its accepted displacement, rotation and selected layers."""
        from . import results

        selected = self._output if output is None else output
        self._check_output(selected)
        if self.shell._reference_position is not None:
            raise NotImplementedError("A curved reference chart needs physical output geometry.")
        section_fields = self.shell.section._output_selection(section_fields)
        self.solve()
        fields, layer_info = self.shell._accepted_display_fields(section_fields)
        result = results.SimulationResult(self.name)
        result.metadata["step"] = self.summary()
        if getattr(self._faces, "spatial", False):
            from .results._shell_points import tool_frame
            result.metadata["spatial_contact"] = tool_frame(self)
        units = self.model.unit_system
        for field in fields:
            name = field.name
            if name in layer_info:
                info = layer_info[name]
                unit = "1" if info["variable"] == "equivalent_plastic_strain" else None
                result.add_field(name, field, location="cells", unit=unit, processing=info)
            else:
                # The assembly recycles the two display buffers between steps.
                owned = field.copy()
                owned.name = name
                displacement = name == "U"
                result.add_field(name, owned, location="nodes" if displacement else "cells",
                    unit=(units.length if units is not None else None) if displacement else "rad",
                    processing={"method": "nodal_interpolation" if displacement else "cell_centre_interpolation",
                                "source_field": "displacement" if displacement else "rotation"})
        return results.complete_result(self, result, output=selected, metadata=metadata,
            strict_output=strict_output, time=self.shell.accepted_time)

class ShellLoadStep(_ShellStage):
    def __init__(self, model, request):
        super().__init__(model, request)
        shell = self.shell
        self.amplitude = amplitudes.as_amplitude(request.option("amplitude"))
        self.incrementation = steps.normalize(request.option("incrementation"))
        self.duration = float(request.option("duration"))
        if not math.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("Expected positive finite shell stage duration.")
        opts = request.option("solver_options") or solvers.NonlinearSolverOptions()
        if not isinstance(opts, solvers.NonlinearSolverOptions):
            raise TypeError("Shell step requires NonlinearSolverOptions.")
        from dolfinx import has_petsc
        self.options = opts.petsc_options()
        if not has_petsc:
            from .backends._newton import direct_policy
            from .backends._compiled_forms import UnsupportedForm
            from .interactions import ShellSurfaceContact
            from .boundary_models._profile_contact import ShellProfileContact
            direct_policy(self.options)
            if shell._reference_position is not None or any(
                    not isinstance(b, (ShellSurfaceContact, ShellProfileContact))
                    for b in model.boundary_models):
                raise UnsupportedForm(
                    "Use PETSc for curved reference shells or other tool families."
                )
        # Inspect the convergence reason in the assembly: an ordinary divergent
        # SNES must take the typed cutback path, not escape as a PETSc exception.
        self.options["snes_error_if_not_converged"] = False
        self.name = request.option("name") or "shell_load"
        self._bind_work()

    def summary(self):
        return {"name": self.name, "kind": "plastic_shell_load",
                "loads": self.load_names, "boundaries":tuple(self.contacts), "duration": self.duration,
                "amplitude": self.amplitude.summary(), "incrementation": self.incrementation.summary()}

    def contact_preflight(self):
        """Inspect spatial tool gaps without advancing the shell."""
        policy = self.incrementation
        first = policy.initial if policy.automatic else policy.load_factors[0]
        return self._faces.preflight(self.bcs, self.shell.accepted_time + first * self.duration)

    def solve(self, *, accepted=None):
        self.shell.solve_load_path(self.work, self.bcs, coefficient=self.scale,
            amplitude=self.amplitude, incrementation=self.incrementation, duration=self.duration,
            options=self.options, accepted=accepted, time_controls=self._faces.time_controls,
            increment_solver=self._faces.advance)
        return self.shell.state
