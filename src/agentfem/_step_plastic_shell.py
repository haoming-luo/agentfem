# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Proportional reference loading on a history-bearing shell section."""

import math
from os import PathLike

import ufl
from dolfinx import fem

from . import amplitudes, constraints, loads, solvers, steps
from .boundary_models import ShellProfileContact


def _accepted_face_resultant(faces,name,*,about=(0.,0.,0.)):
    """Report a global wrench without making the assembly depend on reporting."""
    import numpy as np
    from .results.quantities import ForceMomentResultant, integral
    face,traction,_,measure = faces._accepted_face(name)
    origin = np.asarray(about,dtype=float)
    if origin.shape!=(3,) or not np.isfinite(origin).all():
        raise ValueError("Expected a finite three-component moment origin.")
    moment = ufl.cross(face-ufl.as_vector(origin.tolist()),traction)
    def integrate(expr):
        return integral(expr,measure=measure,comm=faces.shell.section.domain.comm)
    return ForceMomentResultant(integrate(traction),integrate(moment),origin,
                                integrate(ufl.as_ufl(1.)),"shell_profile_reference_area")


class ShellLoadStep:
    def __init__(self, model, request):
        shell = request.target
        self.model = model
        self._output = request.option("output")
        self._check_output(self._output)
        if (model.domain is not shell.section.domain or len(model.materials) != 1
                or model.materials[0].item is not shell.section.material
                or model.materials[0].region is not None):
            raise ValueError("Shell step requires its assembly's mesh and whole-domain material.")
        if (model.eigenstrains or model.study.assumption != "shell"
                or any(not isinstance(b,ShellProfileContact) for b in model.boundary_models)):
            raise ValueError("Expected shell reference loads, fixed constraints and supported profile contact.")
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
            if isinstance(load,loads.ShellFaceTraction):
                if shell._reference_position is not None or load.measure.ufl_domain()!=model.domain.ufl_domain():
                    raise ValueError("Shell face traction requires the same flat reference surface.")
                terms.append(load.form(shell,test))
                continue
            if isinstance(load, loads.BodyLoad):
                if (load.value.ufl_shape != (3,) or load.measure.integral_type() != "cell"
                        or load.measure.ufl_domain() not in (None, model.domain.ufl_domain())
                        or any(d != model.domain.ufl_domain() for d in ufl.domain.extract_domains(load.value))):
                    raise ValueError("Shell distributed loads require three force components per reference mesh area.")
                terms.append(load.form(translation if shell._reference_position is None
                                       else shell._reference_area_ratio*translation))
                continue
            if not isinstance(load, (loads.ShellEdgeMoment, loads.BoundaryLoad)):
                raise TypeError("Expected a shell edge moment, edge traction or distributed reference-area load.")
            if getattr(load.location, "domain", None) is not model.domain:
                raise ValueError("Shell edge load belongs to a different mesh or has no edge location.")
            if isinstance(load, loads.BoundaryLoad) and (
                    load.measure.integral_type() != "exterior_facet" or load.value.ufl_shape != (3,)):
                raise ValueError("Shell edge tractions require a boundary measure and three global components.")
            if shell._reference_position is not None:
                from dataclasses import replace
                X = shell._reference_position
                n = ufl.FacetNormal(model.domain)
                # The parameter mesh is in XY. A chart unit tangent is
                # (-ny, nx); its image gives physical length per chart length.
                tangent = -n[1]*X.dx(0) + n[0]*X.dx(1)
                load = replace(load, value=ufl.sqrt(ufl.dot(tangent, tangent))*load.value)
            terms.append(load.form(test if isinstance(load, loads.ShellEdgeMoment) else translation))
        if not terms and not model.boundary_models:
            raise ValueError("Activate a shell load or profile contact.")
        self.shell = shell
        self.name = request.option("name") or "shell_load"
        self.load_names = tuple(load.name for load in model.loads)
        self.scale = fem.Constant(model.domain, float(self.amplitude(0.)))
        from .operators._shell_contact_state import ShellFaceEquilibrium
        bindings = shell._contact_history.rows.copy()
        try:
            self._faces = ShellFaceEquilibrium(shell,model.boundary_models,test,self.incrementation)
        except Exception:
            # A later invalid boundary must not reserve an earlier tool name.
            shell._contact_history.rows = bindings
            raise
        self.contacts = self._faces.contacts
        self.work = sum((self.scale*term for term in terms),self._faces.work)

    def summary(self):
        return {"name": self.name, "kind": "plastic_shell_load",
                "loads": self.load_names, "boundaries":tuple(self.contacts), "duration": self.duration,
                "amplitude": self.amplitude.summary(), "incrementation": self.incrementation.summary()}

    @property
    def tool_travel(self):
        return self._faces.tool_travel

    def contact_resultant(self,name,*,about=(0.,0.,0.)):
        return _accepted_face_resultant(self._faces,name,about=about)

    def frozen_contact_load(self,name):
        return self._faces.frozen_contact_load(name)

    def contact_work(self,name):
        """Work on the sheet along the accepted tool path, in model force × length units."""
        return self._faces.contact_work(name)

    def solve(self, *, accepted=None):
        self.shell.solve_load_path(self.work, self.bcs, coefficient=self.scale,
            amplitude=self.amplitude, incrementation=self.incrementation, duration=self.duration,
            options=self.options, accepted=accepted, time_controls=self._faces.time_controls,
            increment_solver=self._faces.advance)
        return self.shell.state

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
