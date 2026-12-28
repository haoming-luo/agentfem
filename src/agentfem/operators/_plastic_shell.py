# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Private finite-rotation shell assembly on an oriented XY parameter domain."""

from functools import cached_property

import numpy as np
import ufl
import json
from pathlib import Path

from ..constitutive._surface_quadrature import (
    SectionReturnFailure, SectionTrialRejected, SurfaceSectionQuadrature,
)
from ._finite_shell import rotation_matrix, section_internal_forms, shell_face_position
from ._linear_shell import _check_nonlinear_shell


def _flat_kinematics(state):
    u, theta = ufl.split(state)
    normal = ufl.as_vector((0., 0., 1.))
    rotation = rotation_matrix(theta)
    director = rotation * normal
    return normal, rotation, director, ufl.Identity(3) + ufl.grad(u), ufl.grad(director)


def _section_gradient(mid, slope):
    return ufl.as_vector([a[i, j] for a in (mid, slope) for i in range(3) for j in range(2)])


def _localize(state, translation, expression):
    _, theta = ufl.split(state)
    local = ufl.as_vector([translation[i] for i in range(3)] + [theta[i] for i in range(3)])
    return ufl.replace(expression, {state: local})


def plastic_shell(model, *, thickness, layers=5, local_gradients=False):
    """Finite rotations on a flat XY triangle or four-node quad midsurface.

    Use one whole-domain history material. Quads use tied transverse shear
    and 2 x 2 in-plane integration; the triangle uses P2/CR1 as before.
    """
    from dolfinx import fem
    from ..spaces import _shell_space
    if model.study.assumption != "shell" or model.study.dimension != 3:
        raise ValueError("Expected a three-dimensional shell study.")
    if len(model.materials) != 1 or model.materials[0].region is not None:
        raise ValueError("Expected one material assigned to the whole shell.")
    material = model.materials[0].item
    state = fem.Function(_shell_space(model.domain))
    return PlasticShellAssembly(state, material, thickness=thickness, layers=layers,
                                local_gradients=local_gradients)


class PlasticShellAssembly:
    """Evaluate one Newton candidate from committed thickness histories."""

    def __init__(self, state, material, *, thickness, layers=5, degree=2, reference_surface=None,
                 local_gradients=False):
        if any(getattr(material, key, None) is None for key in ("young", "poisson", "state_schema")):
            raise ValueError("Plastic shells require a history material with young, poisson and state_schema "
                             "(e.g. Hill48Plasticity or FiniteStrainJ2Logarithmic).")
        if reference_surface is not None and callable(getattr(material, "_update_sheet_batch", None)):
            raise ValueError("Plane-stress sheet materials require a flat reference chart.")
        W = state.function_space
        domain = W.mesh
        du, test = ufl.TrialFunction(W), ufl.TestFunction(W)
        quad = domain.topology.cell_name() == "quadrilateral"
        if quad:
            from ._linear_shell import _section_parameters
            from ._mitc4 import check_space, finite_tied_shear
            if reference_surface is not None or degree != 2:
                raise ValueError("Four-node plastic shells require a flat XY reference, "
                                 "and 2x2 integration.")
            _section_parameters(material.young, material.poisson, thickness, 5/6, 1.)
            check_space(domain.ufl_domain(), du, test)
        else:
            _check_nonlinear_shell(W, young=material.young, poisson=material.poisson,
                                   thickness=thickness)
        heights = domain.comm.allgather(np.unique(domain.geometry.x[:, 2]))
        if len(np.unique(np.concatenate(heights))) != 1:
            raise ValueError("Plastic shell parameter meshes require a flat XY midsurface.")
        self.section = SurfaceSectionQuadrature(domain, material, thickness=thickness,
                                                layers=layers, degree=degree)
        self.z = .5*thickness*np.polynomial.legendre.leggauss(layers)[0]
        self.state = state
        self._accepted_state = state.copy()
        self.accepted_time = 0.
        self._revision = 0
        self.accepted_increment = 0
        self._spatial_states = {}
        self._tool_travels = {}  # accepted translational coordinates, keyed by boundary name
        from ._shell_contact_state import ShellContactHistory
        self._contact_history = ShellContactHistory(domain)
        u, theta = ufl.split(state)
        self.reference_maps = None
        self._chart_signature = None
        normal, R, d, F, slope = _flat_kinematics(state)
        mid = F
        area = 1.
        if reference_surface is not None:
            # The flat mesh is a parameter domain; reference_surface is the
            # actual oriented, smooth placement X(s1,s2). All unknowns are
            # global Cartesian translations and rotation vectors.
            X = reference_surface
            from ufl.algorithms.analysis import extract_coefficients, extract_constants
            if X.ufl_shape != (3,) or extract_coefficients(X) or extract_constants(X):
                raise ValueError("Expected a fixed three-component geometry expression of chart coordinates.")
            from ufl.algorithms.signature import compute_expression_signature
            if ufl.domain.extract_domains(X) != (domain.ufl_domain(),):
                raise ValueError("Shell reference geometry must use the shell parameter domain.")
            self._chart_signature = compute_expression_signature(X, {domain.ufl_domain(): 0})
            if len(set(domain.comm.allgather(self._chart_signature))) != 1:
                raise ValueError("Shell reference geometry differs between ranks.")
            def pair(a, b):
                return ufl.as_matrix([[a[i], b[i]] for i in range(3)])
            a, b = X.dx(0), X.dx(1)
            cross = ufl.cross(a, b)
            area = ufl.sqrt(ufl.dot(cross, cross))
            normal = cross/area
            e1 = a/ufl.sqrt(ufl.dot(a, a))
            e2 = ufl.cross(normal, e1)
            frame = ufl.as_matrix([[e1[i], e2[i], normal[i]] for i in range(3)])
            axes = pair(e1, e2)
            jm = axes.T*pair(a, b)
            js = axes.T*pair(normal.dx(0), normal.dx(1))
            geometry = ufl.as_vector([m[i,j] for m in (jm, js) for i in range(2) for j in range(2)])
            # An affine chart's derivatives reduce to literals. Keep a domain
            # after symbolic simplification so FFCx uses this coordinate element.
            from dolfinx import fem
            geometry = fem.Constant(domain, 1.)*geometry
            data = self.section.layers[0].compile_expression(geometry, value_shape=(8,)).evaluate().reshape(-1,2,2,2)
            A, K = data[:, 0], data[:, 1]
            valid = np.isfinite(data).all() and np.all(np.linalg.det(A) > 0)
            if valid:
                shape = K @ np.linalg.inv(A)
                valid = all(np.all(np.linalg.eigvalsh(np.eye(2)+z*.5*(shape+shape.swapaxes(-1,-2))) > 0)
                            for z in (-.5*thickness, .5*thickness))
            if not all(domain.comm.allgather(bool(valid))):
                raise ValueError("Shell chart is singular or folds inside the reference thickness.")
            self.reference_maps = A[:,None] + self.z[None,:,None,None]*K[:,None]
            self._inverse_maps = np.linalg.inv(self.reference_maps)
            d = R*normal
            mid = frame.T*pair((X+u).dx(0), (X+u).dx(1))
            slope = frame.T*pair(d.dx(0), d.dx(1))
            F = mid*ufl.inv(jm)
        self._reference_position = reference_surface
        self._reference_area_ratio = area
        self._reference_director = normal
        g = _section_gradient(mid, slope)
        self._local_translation=None
        def stable(expr):
            return expr
        if local_gradients:
            from ..kernel._local_gradient import LocalTranslation
            self._local_translation=LocalTranslation(state)
            def stable(expr):
                # Remove rigid translation only inside the gradient terms.
                return _localize(state, self._local_translation.field, expr)
        self._gradient_expression = stable(g)
        fields = self.section.transaction.trial
        residual, jacobian = section_internal_forms(state, g, fields["resultants"].function,
            fields["tangent"].function, self.section.measure)
        shear = (finite_tied_shear(domain, u, theta, normal) if quad else
                 ufl.as_vector([ufl.dot(d, F[:, j]) for j in range(2)]))
        relative = R.T*F
        drill = .5*(relative[1, 0]-relative[0, 1])
        if reference_surface is not None:
            shear = F.T*(frame.T*d)
            relative = frame.T*R.T*frame*F
            drill = .5*(relative[1,0]-relative[0,1])
        size2 = (ufl.CellDiameter(domain)**2 if reference_surface is None else
                 2*ufl.CellVolume(domain)*area)
        # Keep section parameters live: changing alloy or sheet gauge
        # must not create a new element kernel.
        from dolfinx import fem
        shear_weight = fem.Constant(domain, float(.5*(5/6)*material.young/(2*(1+material.poisson))*thickness))
        drill_weight = fem.Constant(domain, float(.5*material.young*thickness**3))
        auxiliary = (shear_weight*ufl.dot(shear, shear)
                     + drill_weight/size2*drill**2)*area*self.section.measure
        self.auxiliary_energy = stable(auxiliary)
        extra = ufl.derivative(auxiliary, state, test)
        self.residual = stable(residual+extra)
        self.jacobian = stable(jacobian+ufl.derivative(extra, state, du))

    @cached_property
    def evaluate(self):
        return self.section.layers[0].compile_expression(self._gradient_expression, value_shape=(12,))

    @property
    def displacement(self):
        """Live translational field for constraints and sampling."""
        return self.state.sub(0)

    @property
    def rotation(self):
        """Live rotational field for constraints."""
        return self.state.sub(1)

    def guess_translation(self, *, component, value):
        """Initialize one displacement component before the first accepted increment."""
        if self.accepted_time != 0. or component not in ("x", "y", "z") or not np.isfinite(float(value)):
            raise ValueError("Use a finite initial translation on x, y or z before loading.")
        field = self.displacement.sub(("x", "y", "z").index(component))
        field.interpolate(lambda x: np.full(x.shape[1], float(value)))
        field.x.scatter_forward()

    def face_position(self, *, signed_offset, thickness_mode="fixed_nominal"):
        """Follow the director. The optional flat-sheet update enforces t J_area = t0."""
        if thickness_mode == "isochoric":
            if self._reference_position is not None:
                raise ValueError("Isochoric offsets require a flat XY reference sheet.")
            # Keep J inside the UFL expression. Both virtual work and its
            # Newton derivative must include the movement of the offset.
            mid = shell_face_position(self.state, self._reference_director, signed_offset=0.)
            area = ufl.cross(mid.dx(0), mid.dx(1))
            signed_offset = signed_offset / ufl.sqrt(ufl.dot(area, area))
        elif thickness_mode != "fixed_nominal":
            raise ValueError("Expected fixed_nominal or isochoric shell face thickness.")
        return shell_face_position(self.state, self._reference_director, signed_offset=signed_offset,
                                   reference_position=self._reference_position)

    def retained_section_snapshot(self, parent, cell_map):
        """Stage accepted layer data for a same-chart, same-rule native submesh.

        Does not change either shell. Translations and rotations must be
        transferred separately before the child can start a new increment.
        """
        from dolfinx import fem
        from ..constitutive._submesh_points import retained_point_indices
        from ..constitutive.quadrature import _material_record

        source, target = parent.section, self.section
        old, new = source.domain, target.domain
        compatible = (
            cell_map.dim == new.topology.dim == old.topology.dim
            and cell_map.topology._cpp_object == old.topology._cpp_object
            and cell_map.sub_topology._cpp_object == new.topology._cpp_object
            and parent._chart_signature == self._chart_signature
            and source.transaction.metadata == target.transaction.metadata
            and _material_record(source.material) == _material_record(target.material)
            and source.degree == target.degree and source.scheme == target.scheme
            and np.array_equal(source.reference_field.points,target.reference_field.points)
            and np.array_equal(source.reference_field.weights,target.reference_field.weights))
        if not all(new.comm.allgather(compatible)):
            raise ValueError("Retained shell requires matching topology map, physical chart, material and section rule.")

        def coordinates(section):
            domain = section.domain
            layout = domain.topology.index_map(domain.topology.dim)
            rows = np.arange(layout.size_local+layout.num_ghosts,dtype=np.int32)
            expr = fem.Expression(ufl.SpatialCoordinate(domain),section.reference_field.points)
            return rows,expr.eval(domain,rows)

        _, src = coordinates(source)
        rows, dst = coordinates(target)
        error = None
        try:
            gather = retained_point_indices(cell_map.sub_topology_to_topology(rows,False),src,dst)
        except ValueError as exc:
            error = str(exc)
        errors = new.comm.allgather(error)
        if any(errors):
            raise ValueError(next(e for e in errors if e))
        return {name: values[gather] for name,values in source.snapshot().items()}

    def _accept_current(self, time):
        if getattr(self,"_stage_face_history",None) is not None:
            self._stage_face_history()
        self.section.commit()
        if self._local_translation is not None:
            self._local_translation.accepted_tail.x.array[:]=self._local_translation.tail.x.array
        self._accepted_state.x.array[:] = self.state.x.array
        self.accepted_time = float(time)
        self.accepted_increment += 1
        self._revision += 1

    def inherit_retained_state(self, parent, cell_map):
        """Initialize an unused child from a parent's last accepted increment."""
        from ..constitutive._submesh_points import retained_shell_dofs
        comm = self.section.domain.comm
        if not all(comm.allgather(self.accepted_time == 0. and parent.accepted_time > 0.)):
            raise ValueError("Expected a fresh child and an accepted parent increment.")
        if parent._local_translation is not None and self._local_translation is None:
            raise ValueError("A retained child must preserve the parent's compensated translations.")
        history = self.retained_section_snapshot(parent,cell_map)
        error = None
        try:
            ids = retained_shell_dofs(parent.state.function_space,self.state.function_space,cell_map)
            values = parent._accepted_state.x.array[ids]
        except ValueError as exc:
            error = str(exc)
        errors = comm.allgather(error)
        if any(errors):
            raise ValueError(next(e for e in errors if e))
        self.section.restore(history)
        self.state.x.array[:] = values
        self.state.x.scatter_forward()
        self._accepted_state.x.array[:] = self.state.x.array
        if self._local_translation is not None and parent._local_translation is not None:
            self._local_translation.tail.x.array[:]=parent._local_translation.accepted_tail.x.array[ids]
            self._local_translation.accepted_tail.x.array[:]=self._local_translation.tail.x.array
        self.accepted_time = parent.accepted_time
        self.accepted_increment = parent.accepted_increment
        self._revision += 1

    def write_accepted_fields(self, write_fields, *, section_fields=None):
        """Write committed U, cell-centre rotation and requested thickness fields.

        Pass a standard writer's frame method. The mapping selects one-based
        Gauss points per material variable; returned metadata describes their
        locations and recovery. The reference mesh is not deformed.
        """
        display, metadata = self._accepted_display_fields(section_fields)
        write_fields(self.accepted_time, *display)
        return metadata

    def _accepted_display_fields(self, section_fields):
        from dolfinx import fem
        if self._reference_position is not None:
            raise NotImplementedError("A curved reference chart needs physical output geometry.")
        selected = {} if section_fields is None else section_fields
        fields, metadata = [], {}
        for variable, points in selected.items():
            for point in points:
                field, info = self.section.accepted_section_field(variable, point=point)
                if field.name in metadata:
                    raise ValueError(f"Duplicate shell output field {field.name}.")
                fields.append(field)
                metadata[field.name] = info
        if not hasattr(self, "_display_kinematics"):
            self._display_kinematics = tuple(fem.Function(
                fem.functionspace(self.section.domain, (family, degree, (3,))), name=name)
                for family, degree, name in (("Lagrange", 1, "U"), ("DG", 0, "UR_CELL")))
        for i, field in enumerate(self._display_kinematics):
            field.interpolate(self._accepted_state.sub(i))
        return (*self._display_kinematics, *fields), metadata

    def _equilibrium_forms(self, external_work):
        # External virtual work need not be a dead load: e.g. a traction
        # acting at a rotating offset has a geometric load tangent.
        if self.state not in external_work.coefficients():
            return self.residual-external_work, self.jacobian
        tangent = ufl.derivative(external_work, self.state, ufl.TrialFunction(self.state.function_space))
        return self.residual-external_work, self.jacobian-tangent

    def refresh(self, *, time, dt, limit_stretch=False, _pool=None, _linearize=True):
        if self._local_translation is not None:
            self._local_translation.update()
        g = self.evaluate.evaluate().reshape(-1, 2, 3, 2)
        if (self.reference_maps is None and not limit_stretch
                and self.section._try_affine(g, time=time, dt=dt, pool=_pool, linearize=_linearize)):
            return
        columns = g[:, None, 0]+self.z[None, :, None, None]*g[:, None, 1]
        if self.reference_maps is not None:
            columns = columns @ self._inverse_maps
        if limit_stretch:
            from ._coupled_shell_tool import check_stretch
            check_stretch(self.section.transaction.committed["F"].values[..., :2], columns)
        normal = np.cross(columns[..., 0], columns[..., 1])
        # An orthogonal initial guess is objective even for rotations beyond
        # 90 degrees. Degenerate layers are rejected collectively by update.
        length = np.linalg.norm(normal, axis=-1, keepdims=True)
        seed = np.divide(normal, length, out=np.zeros_like(normal), where=length>0)
        try:
            self.section.update(np.concatenate((columns, seed[..., None]), axis=-1), time=time, dt=dt,
                                reference_maps=self.reference_maps)
        except SectionReturnFailure as exc:
            from ..diagnostics import ComputationalFailure
            raise ComputationalFailure(dict(
                code="AF-SHELL-MATERIAL-RETURN", stage="material_update",
                time=float(time), dt=float(dt), accepted_time=self.accepted_time,
                accepted_increment=self.accepted_increment, failures=exc.failures,
                suggestions=["Reduce the load increment or use steps.automatic; check the material data."],
            ), f"{exc} Trial time={time:g}, dt={dt:g}; last accepted time={self.accepted_time:g}.") from exc

    def solve_increment(self, external_work, bcs, *, time, dt, options, update_faces=None):
        """One transaction for all displacements, rotations and layers."""
        from dolfinx import has_petsc
        if not np.isfinite([time, dt]).all() or dt <= 0 or not np.isclose(
                time-self.accepted_time, dt, rtol=1e-12, atol=0.):
            raise ValueError("Increment must start at the accepted physical time.")
        accepted_layers = self.section.snapshot()
        callback_error = None

        def update():
            nonlocal callback_error
            from ..diagnostics import ComputationalFailure
            try:
                self.refresh(time=time, dt=dt)
                if update_faces is not None:
                    update_faces()
            except (SectionTrialRejected, ComputationalFailure, KeyboardInterrupt) as exc:
                # A PETSc callback can obscure the original exception. Keep
                # the actual cause for this attempt only, never infer it from 101.
                callback_error = exc
                raise

        try:
            solve = self._snes_increment if has_petsc else self._serial_increment
            count = solve(external_work, bcs, options, time, update)
            self._accept_current(time)
            return count
        except (Exception, KeyboardInterrupt) as error:
            self.state.x.array[:] = self._accepted_state.x.array
            self.state.x.scatter_forward()
            local = self._local_translation
            if local is not None:
                local.tail.x.array[:] = local.accepted_tail.x.array
            self.section.restore(accepted_layers)
            if callback_error is not None and callback_error is not error and not isinstance(error, KeyboardInterrupt):
                raise callback_error from error
            raise

    def _serial_increment(self, work, bcs, options, time, update):
        from ..backends import _newton
        from ..diagnostics import ComputationalFailure
        policy = _newton.direct_policy(options)
        previous = getattr(self, "_serial_binding", None)
        if previous is None or previous[0] is not work:
            bound = _newton.prepare(*self._equilibrium_forms(work), self.state, bcs, policy)
            self._serial_binding = work, bound
        residual, tangent = self._serial_binding[1]
        # Match SNES absolute OR relative convergence, including force
        # brackets that require the absolute threshold alone.
        relative = options.get("snes_rtol", policy.relative_tolerance)
        outcome = _newton.attempt(
            self.state, residual, tangent, bcs, policy, update=update,
            translation=self._local_translation,
            convergence_limit=lambda norm: max(policy.absolute_tolerance, relative*norm))
        if not outcome.converged:
            norm = outcome.residual_norm
            raise ComputationalFailure(dict(code="AF-SHELL-NONLINEAR-DIVERGENCE",
                stage="nonlinear_solve", time=float(time), iterations=outcome.iterations,
                residual_norm=float(norm) if np.isfinite(norm) else None,
                reason=outcome.rejection_reason, backend="serial_newton",
                suggestions=["Inspect the last accepted state and the requested increment."]),
                f"Plastic shell increment rejected at time {time:g}: {outcome.rejection_reason}")
        return outcome.iterations

    def _snes_increment(self, external_work, bcs, options, time, update):
        from dolfinx.fem import petsc as fp
        from petsc4py import PETSc
        state = self.state
        residual_form, jacobian_form = self._equilibrium_forms(external_work)
        problem = fp.NonlinearProblem(residual_form, state, bcs=bcs,
            J=jacobian_form, petsc_options_prefix="afm_private_plastic_shell_",
            petsc_options=options)
        # SNES owns these callbacks. Capturing its owning NonlinearProblem
        # here would keep the PETSc solver (and MPI contexts) alive.
        F_form, J_form = problem.F, problem.J
        previous_iterate = None
        local=self._local_translation
        physical=None
        if local is not None:
            # SNES iterates relative to a fixed starting translation. A
            # correction smaller than an ulp of the total displacement
            # must still affect strain. The boundary and load callbacks
            # continue to receive physical, not incremental, positions.
            from ..kernel._local_gradient import compensated_add
            from dolfinx import fem
            delta=fem.Function(state.function_space)
            base=np.where(local.translation,self._accepted_state.x.array,0.)
            delta.x.array[:]=(state.x.array-base)+local.tail.x.array
            fp.assign(delta,problem.x)
            physical=problem.x.duplicate()
        def refresh_section():
            nonlocal previous_iterate
            # Only within this solve: committed history, time, and loads are fixed.
            # Parallel ranks must all enter the collective section update.
            values = state.x.array if local is None else delta.x.array
            serial = self.section.domain.comm.size == 1
            if serial and previous_iterate is not None and np.array_equal(values, previous_iterate):
                return
            update()
            if serial:
                previous_iterate = values.copy()
        def refresh(x):
            x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
            if local is None:
                fp.assign(x,state)
            else:
                fp.assign(x,delta)
                state.x.array[:],local.tail.x.array[:]=compensated_add(base,delta.x.array)
                fp.assign(state,physical)
            refresh_section()
            return x if local is None else physical
        def residual(snes, x, b):
            fp.assemble_residual(snes, refresh(x), b, state, F_form, J_form, bcs)
        def jacobian(snes, x, A, P):
            fp.assemble_jacobian(snes, refresh(x), A, P, state, J_form, None, bcs)
        problem.solver.setFunction(residual, problem.b)
        problem.solver.setJacobian(jacobian, problem.A, problem.P_mat)
        try:
            if local is None:
                problem.solve()
            else:
                problem.solver.solve(None,problem.x)
                refresh(problem.x)
            reason = problem.solver.getConvergedReason()
            if reason <= 0:
                from ..diagnostics import ComputationalFailure
                iterations = problem.solver.getIterationNumber()
                residual_norm = problem.solver.getFunctionNorm()
                raise ComputationalFailure(dict(code="AF-SHELL-NONLINEAR-DIVERGENCE",
                    stage="nonlinear_solve", reason=int(reason), time=float(time),
                    iterations=int(iterations), residual_norm=float(residual_norm)
                    if np.isfinite(residual_norm) else None,
                    suggestions=["Inspect the last accepted state and the requested increment."]),
                    f"Plastic shell increment rejected (SNES reason {reason}, time={time:g}, "
                    f"iterations={iterations}, residual={residual_norm:.6g}).")
            refresh_section()
            return int(problem.solver.getIterationNumber())
        finally:
            # Avoid retaining the Python callbacks and their PETSc problem.
            problem.solver.setFunction(None)
            problem.solver.setJacobian(None)
            if physical is not None:
                physical.destroy()

    def solve_load_path(self, external_work, bcs, *, coefficient, amplitude,
                        incrementation, duration, options, accepted=None, time_controls=(),
                        increment_solver=None):
        """Advance a scalar load on an existing shell without rebuilding its history.

        The amplitude is evaluated at the normalized stage coordinate (0 to 1).
        The material receives the elapsed time on the assembly clock. A callback
        sees only accepted increments; it may checkpoint or publish a frame.
        """
        from ..steps import AutomaticIncrementation, FixedIncrementation
        from ..diagnostics import ComputationalFailure
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Expected a positive finite stage duration.")
        adaptive = isinstance(incrementation, AutomaticIncrementation)
        if not adaptive and not isinstance(incrementation, FixedIncrementation):
            raise TypeError("Use steps.fixed, steps.at or steps.automatic for a shell load path.")
        if adaptive and incrementation.maximum_inelastic_increment is not None:
            raise ValueError("Shell load paths do not yet measure the inelastic increment limit.")
        start = self.accepted_time
        points = None if adaptive else iter(incrementation.load_factors)
        # For an increment-indexed path, n * (i / n) can depend on where
        # the run was split. Keep physical controls on the same exact ticks;
        # never round a user-supplied nonuniform or adaptive schedule.
        unit_ticks = (
            not adaptive and duration == incrementation.increments
            and all(f == i / incrementation.increments
                    for i, f in enumerate(incrementation.load_factors, 1))
        )
        size = incrementation.initial if adaptive else None
        fraction = 0.
        committed_count = cuts = 0
        previous_increment = None
        while fraction < 1.:
            if adaptive and committed_count >= incrementation.max_increments:
                raise RuntimeError("Shell load path exhausted the accepted increment budget.")
            end = min(1.,fraction+size) if adaptive else next(points)
            if (adaptive and 1.-end <= 1.e-12) or (not adaptive and end == incrementation.load_factors[-1]):
                end = 1.
            value = float(amplitude(end))
            if not np.isfinite(value):
                raise ValueError("Shell load amplitude must be finite.")
            old_value = float(coefficient.value)
            old = self.state.x.array.copy() if adaptive else None
            time = start + (committed_count + 1 if unit_ticks else duration * end)
            controls = [(c,float(c.value),float(history(time))) for c,history in time_controls]
            if any(not np.isfinite(new) for _,_,new in controls):
                raise ValueError("Prescribed shell tool motion must be finite.")
            coefficient.value = value
            for c,_,new in controls:
                c.value = new
            try:
                if previous_increment is not None:
                    delta, previous_size = previous_increment
                    self.state.x.array[:] = old + delta*((end-fraction)/previous_size)
                    self.state.x.scatter_forward()
                solve = self.solve_increment if increment_solver is None else increment_solver
                iterations = solve(external_work,bcs,time=time,
                                                  dt=time-self.accepted_time,options=options)
            except (Exception, KeyboardInterrupt) as exc:
                coefficient.value = old_value
                for c,previous,_ in controls:
                    c.value = previous
                if old is not None:
                    self.state.x.array[:] = old
                    self.state.x.scatter_forward()
                if not (adaptive and isinstance(exc, ComputationalFailure)
                        and exc.diagnostic["code"] in {"AF-SHELL-NONLINEAR-DIVERGENCE",
                                                       "AF-SHELL-MATERIAL-RETURN",
                                                       "AF-SHELL-AMBIGUOUS-PROJECTION",
                                                       "AF-TOOL-LINE-SEARCH","AF-TOOL-ITERATION-LIMIT",
                                                       "AF-TOOL-SINGULAR","AF-TOOL-PREDICTOR"}):
                    raise
                size = incrementation.after_failure(end-fraction)
                cuts += 1
                if size < incrementation.minimum or cuts > incrementation.max_cutbacks:
                    raise
                continue
            if adaptive:
                previous_increment = self.state.x.array-old,end-fraction
                size = incrementation.after_convergence(end-fraction,iterations)
            fraction = end
            committed_count += 1
            cuts = 0
            if accepted is not None:
                accepted(self,fraction)
        return committed_count

    def solve_coupled_tool_increment(self, external_work, bcs, *, travel, reaction,
                                     target, bracket, force_atol, time, dt, options,
                                     predicted_travel=None, timers=None):
        """Equilibrate one translating tool and the sheet at the same time.

        Supply the work on the sheet and the scalar reaction form with the
        target sign convention. On a rejected joint Newton step only, reuse
        the last accepted state and solve the same positive force target by
        bracketed equilibrium. Both paths enforce absolute equilibrium.
        Returns (Newton iterations, evaluations), or (None, None) on fallback.
        """
        from ..diagnostics import ComputationalFailure
        from ._coupled_shell_tool import coupled_tool_increment
        if not np.isfinite(target) or target <= 0:
            raise ValueError("Force-controlled tool requires a positive compression target.")
        try:
            return coupled_tool_increment(self, external_work, bcs, travel=travel,
                reaction=reaction, target=target, bracket=bracket, predictor=predicted_travel,
                force_atol=force_atol, sheet_atol=options["snes_atol"], time=time, dt=dt,
                max_iterations=options.get("snes_max_it", 50), timers=timers,
                package=options.get("pc_factor_mat_solver_type"))
        except ComputationalFailure as exc:
            code = exc.diagnostic["code"]
            if code not in {"AF-TOOL-LINE-SEARCH","AF-TOOL-ITERATION-LIMIT"}:
                raise
            if timers is not None:
                timers["fallback_reason"] = code
        from ..backends._compiled_forms import compile_integral
        self.solve_force_controlled_increment(external_work,bcs,travel=travel,
            reaction=compile_integral(reaction, self.state.function_space),
            target=target,bracket=bracket,force_atol=force_atol,
            time=time,dt=dt,options={**options,"snes_rtol":0.,"snes_stol":0.},local_search=True)
        return None, None

    def solve_force_controlled_increment(self, external_work, bcs, *, travel, reaction,
                                         target, bracket, force_atol, time, dt, options,
                                         local_search=False, predicted_travel=None, update_faces=None):
        """One translating tool; reaction is a local scalar form (compression positive).

        The caller brackets one monotone branch. Every probe starts from
        the same accepted shell and layer history; only the root survives.
        """
        from scipy.optimize import brentq
        from mpi4py import MPI
        from dolfinx import fem
        lo, hi = bracket
        if not np.isfinite([lo, hi, target, force_atol]).all() or not lo < hi or target <= 0 or force_atol <= 0:
            raise ValueError("Expected finite ordered travel bounds, positive target and force tolerance.")
        start = float(travel.value)
        old = self._accepted_state.x.array.copy()
        local=self._local_translation
        old_tail=None if local is None else local.accepted_tail.x.array.copy()
        layers = self.section.snapshot()
        t0 = self.accepted_time
        revision = self._revision
        increment = self.accepted_increment
        last = None
        slope = None
        guess = self.state.x.array.copy() if local_search and not np.array_equal(
            self.state.x.array,old) else None
        def reset():
            self.state.x.array[:] = self._accepted_state.x.array[:] = old
            if local is not None:
                local.tail.x.array[:]=local.accepted_tail.x.array[:]=old_tail
            self.state.x.scatter_forward()
            self.section.restore(layers)
            self.accepted_time = t0
            self._revision = revision
            self.accepted_increment = increment
            travel.value = start
        refresh_options = {} if update_faces is None else {"update_faces":update_faces}
        class ForceReached(Exception):
            """The current equilibrated trial already satisfies the force contract."""
        def probe(position):
            nonlocal last, guess, slope
            reset()
            travel.value = position
            if local_search and guess is not None:
                self.state.x.array[:] = guess
            try:
                self.solve_increment(external_work,bcs,time=time,dt=dt,options=options,**refresh_options)
            except (RuntimeError, ValueError):
                if not local_search or guess is None:
                    raise
                reset()
                travel.value = position
                self.solve_increment(external_work,bcs,time=time,dt=dt,options=options,**refresh_options)
            if local_search:
                guess = self.state.x.array.copy()  # iterate only; never copy trial layer history
            force = self.section.domain.comm.allreduce(fem.assemble_scalar(reaction),op=MPI.SUM)
            if last is not None and position != last[0]:
                slope = (force-target-last[1])/(position-last[0])
            last = position, force-target
            if abs(last[1]) <= force_atol:
                raise ForceReached
            return last[1]
        try:
            lower, upper = lo, hi
            if update_faces is not None:
                # A distant endpoint may cross contact events in one Newton
                # trial. Bracket locally without advancing material history.
                from ._spatial_shell import force_bracket
                lower, upper = force_bracket(probe, start, bracket, target)
            elif local_search and lo < start < hi:
                a = predicted_travel if predicted_travel is not None and lo < predicted_travel < hi else start
                b = a + .05*(hi-a)
                fa = probe(a)
                prior = getattr(self,"_holder_slope",None)
                if prior is not None and prior[0] is reaction and prior[1] == t0:
                    corrected = a-fa/prior[2]
                    if lo < corrected < hi and corrected != a:
                        b = corrected
                fb = probe(b)
                for _ in range(3):
                    if fb == fa:
                        break
                    c = b - fb*(b-a)/(fb-fa)
                    if not lo < c < hi or c in (a,b):
                        break
                    a, fa, b, fb = b, fb, c, probe(c)
            root = brentq(probe,lower,upper)
            mismatch = last[1] if last[0] == root else probe(root)
            if abs(mismatch) > force_atol:
                raise RuntimeError("Tool reaction did not reach the requested force tolerance.")
            return root
        except ForceReached:
            if local_search and update_faces is None and slope and np.isfinite(slope):
                self._holder_slope = reaction,time,slope
            return last[0]
        except Exception:
            reset()
            raise

    def save(self, path, *, path_identity):
        return self._save(path, path_identity=path_identity)

    def _save(self, path, *, path_identity, motion=None):
        from .. import checkpointing as cp
        from .._checkpoint_payloads import SavedState
        path = Path(path)
        comm = self.section.domain.comm
        fields={"shell":self._accepted_state}
        if motion is not None:
            fields.update(motion[0])
        if self._local_translation is not None:
            fields["shell_translation_tail"]=self._local_translation.accepted_tail
        bundle = cp.save_portable_state_bundle(path, state=fields)
        layer_path = path.with_name(f"{path.stem}.{bundle['generation']}.section.npz")
        self.section.save(layer_path)
        shear = self._contact_history.save(path,bundle["generation"])
        error = None
        schema = None
        if comm.rank == 0:
            try:
                record = dict(schema="private-flat-plastic-shell.v1", path_identity=path_identity,
                              time=self.accepted_time, increment=self.accepted_increment, bundle=bundle, section=cp.checkpoint_file_record(layer_path))
                if self._chart_signature is not None:
                    record.update(schema="private-chart-plastic-shell.v1", chart_signature=self._chart_signature)
                if self._local_translation is not None:
                    record["compensated_translations"]=True
                if self._tool_travels:
                    record["tool_travels"] = self._tool_travels
                if self._spatial_states:
                    from ._shell_surface_checkpoint import write_faces
                    record["spatial_contact"] = write_faces(path,bundle["generation"],self._spatial_states)
                    record["schema"] = "flat-plastic-shell.spatial.v1"
                if shear:
                    record["profile_friction"] = shear
                if motion is not None:
                    record.update(schema="flat-plastic-shell.explicit.v1", motion=motion[1])
                cp.atomic_write_text(path, json.dumps(record, allow_nan=False))
                schema = record["schema"]
            except Exception as exc:
                error = str(exc)
        error, schema = comm.bcast((error, schema), root=0)
        if error is not None:
            raise RuntimeError(error)
        return SavedState(
            path=path, schema=schema, step_name="plastic_shell", coordinate_value=self.accepted_time,
            metadata={"accepted_increment": self.accepted_increment},
        )

    def load(self, path, *, path_identity):
        self._load(path, path_identity=path_identity)

    def _load(self, path, *, path_identity, motion=None):
        from .. import checkpointing as cp
        path = Path(path)
        comm = self.section.domain.comm
        record, error = None, None
        if comm.rank == 0:
            try:
                record = json.loads(path.read_text())
                schema = ("private-flat-plastic-shell.v1" if self._chart_signature is None
                          else "private-chart-plastic-shell.v1")
                if "spatial_contact" in record:
                    if self._chart_signature is not None or not record["spatial_contact"]:
                        raise ValueError("Invalid spatial shell checkpoint.")
                    schema = "flat-plastic-shell.spatial.v1"
                if motion is not None:
                    schema = "flat-plastic-shell.explicit.v1"
                if (record["schema"] != schema or record.get("chart_signature") != self._chart_signature
                        or record["path_identity"] != path_identity or not np.isfinite(record["time"])):
                    raise ValueError("Incompatible shell checkpoint identity or time.")
                if type(record.get("increment",0)) is not int or record.get("increment",0)<0:
                    raise ValueError("Invalid shell increment index.")
                cp.validate_checkpoint_record(path.parent, record["section"])
                travels = record.get("tool_travels",{})
                if not isinstance(travels,dict) or any(
                        not isinstance(key,str) or not isinstance(item,dict)
                        or not isinstance(item.get("frame"),str)
                        or not isinstance(item.get("travel"),(int,float)) or not np.isfinite(item["travel"])
                        or ("position" in item and (np.shape(item["position"])!=(2,)
                            or not np.isfinite(item["position"]).all()))
                        or ("work" in item and (not np.isfinite(item["work"]) or
                            np.shape(item.get("planar_force"))!=(2,) or not np.isfinite(item["planar_force"]).all()))
                        for key,item in travels.items()):
                    raise ValueError("Invalid shell tool travel checkpoint.")
            except Exception as exc:
                error = str(exc)
        record, error = comm.bcast((record, error), root=0)
        if error is not None:
            raise ValueError(error)
        old = self.state.x.array.copy()
        local=self._local_translation
        old_tail=None if local is None else local.tail.x.array.copy()
        history = self.section.snapshot()
        from ._shell_surface_checkpoint import read_faces
        spatial = read_faces(path,record.get("spatial_contact"),comm)
        restored_contact = self._contact_history.read(path,record.get("profile_friction",{}))
        try:
            fields={"shell":self.state}
            if motion is not None:
                fields.update(motion[0])
            if record.get("compensated_translations"):
                if local is None:
                    raise ValueError("Enable cell-relative gradients to resume this compensated shell.")
                fields["shell_translation_tail"]=local.tail
            elif local is not None:
                local.tail.x.array[:]=0.
            cp.load_portable_state_bundle(path, state=fields,
                record=record["bundle"]["record"], identities=record["bundle"]["identities"])
            self.section.load(path.parent/record["section"]["path"])
            if motion is not None:
                motion[1](record, spatial)
            if restored_contact.rows:
                self._contact_history.previous_state(self._accepted_state)
            self._contact_history.restore(restored_contact)
            self._accepted_state.x.array[:] = self.state.x.array
            if local is not None:
                local.accepted_tail.x.array[:]=local.tail.x.array
            self.accepted_time = float(record["time"])
            self.accepted_increment = record.get("increment",0)
            self._revision += 1
            self._tool_travels = record.get("tool_travels",{})
            self._spatial_states = spatial
        except Exception:
            self.state.x.array[:] = old
            if local is not None:
                local.tail.x.array[:]=old_tail
            self.state.x.scatter_forward()
            self.section.restore(history)
            raise


# Compatibility for the original private verification route.
FlatPlasticShellAssembly = PlasticShellAssembly
