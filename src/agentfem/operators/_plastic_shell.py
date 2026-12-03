# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Private finite-rotation shell assembly on an oriented XY parameter domain."""

import numpy as np
import ufl
import json
from pathlib import Path

from ..constitutive._surface_quadrature import SurfaceSectionQuadrature
from ._finite_shell import rotation_matrix, section_internal_forms
from ._linear_shell import linear_shell_operator


class PlasticShellAssembly:
    """Evaluate one Newton candidate from committed thickness histories."""

    def __init__(self, state, material, *, thickness, layers=5, degree=2, reference_surface=None):
        W = state.function_space
        domain = W.mesh
        du, test = ufl.TrialFunction(W), ufl.TestFunction(W)
        linear_shell_operator(du, test, young=material.young, poisson=material.poisson,
                              thickness=thickness)
        heights = domain.comm.allgather(np.unique(domain.geometry.x[:, 2]))
        if len(np.unique(np.concatenate(heights))) != 1:
            raise ValueError("This private verification route requires a flat XY midsurface.")
        self.section = SurfaceSectionQuadrature(domain, material, thickness=thickness,
                                                layers=layers, degree=degree)
        self.z = .5*thickness*np.polynomial.legendre.leggauss(layers)[0]
        self.state = state
        self.accepted_time = 0.
        u, theta = ufl.split(state)
        self.reference_maps = None
        normal = ufl.as_vector((0., 0., 1.))
        R = rotation_matrix(theta)
        d = R*normal
        F = ufl.Identity(3)+ufl.grad(u)
        mid, slope = F, ufl.grad(d)
        area = 1.
        if reference_surface is not None:
            # The flat mesh is a parameter domain; reference_surface is the
            # actual oriented, smooth placement X(s1,s2). All unknowns are
            # global Cartesian translations and rotation vectors.
            X = reference_surface
            from ufl.algorithms.analysis import extract_coefficients, extract_constants
            if X.ufl_shape != (3,) or extract_coefficients(X) or extract_constants(X):
                raise ValueError("Expected a fixed three-component geometry expression of chart coordinates.")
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
        g = ufl.as_vector([a[i, j] for a in (mid, slope) for i in range(3) for j in range(2)])
        self.evaluate = self.section.layers[0].compile_expression(g, value_shape=(12,))
        fields = self.section.transaction.trial
        residual, jacobian = section_internal_forms(state, g, fields["resultants"].function,
            fields["tangent"].function, self.section.measure)
        shear = ufl.as_vector([ufl.dot(d, ufl.as_vector([F[i, j] for i in range(3)])) for j in range(2)])
        relative = R.T*F
        drill = .5*(relative[1, 0]-relative[0, 1])
        if reference_surface is not None:
            shear = F.T*(frame.T*d)
            relative = frame.T*R.T*frame*F
            drill = .5*(relative[1,0]-relative[0,1])
        size2 = (ufl.CellDiameter(domain)**2 if reference_surface is None else
                 2*ufl.CellVolume(domain)*area)
        auxiliary = (.5*(5/6)*material.young/(2*(1+material.poisson))*thickness*ufl.dot(shear, shear)
            + .5*material.young*thickness**3/size2*drill**2)*area*self.section.measure
        self.auxiliary_energy = auxiliary
        extra = ufl.derivative(auxiliary, state, test)
        self.residual = residual+extra
        self.jacobian = jacobian+ufl.derivative(extra, state, du)

    def refresh(self, *, time, dt):
        g = self.evaluate.evaluate().reshape(-1, 2, 3, 2)
        columns = g[:, None, 0]+self.z[None, :, None, None]*g[:, None, 1]
        if self.reference_maps is not None:
            columns = columns @ self._inverse_maps
        normal = np.cross(columns[..., 0], columns[..., 1])
        # An orthogonal initial guess is objective even for rotations beyond
        # 90 degrees. Degenerate layers are rejected collectively by update.
        length = np.linalg.norm(normal, axis=-1, keepdims=True)
        seed = np.divide(normal, length, out=np.zeros_like(normal), where=length>0)
        self.section.update(np.concatenate((columns, seed[..., None]), axis=-1), time=time, dt=dt,
                            reference_maps=self.reference_maps)

    def solve_increment(self, external_work, bcs, *, time, dt, options):
        """Existing SNES assembly, refreshed at every residual/Jacobian probe."""
        from dolfinx.fem import petsc as fp
        from petsc4py import PETSc
        state = self.state
        if not np.isfinite([time, dt]).all() or dt <= 0 or not np.isclose(
                time-self.accepted_time, dt, rtol=1e-12, atol=0.):
            raise ValueError("Increment must start at the accepted physical time.")
        old = state.x.array.copy()
        accepted_layers = self.section.snapshot()
        problem = fp.NonlinearProblem(self.residual-external_work, state, bcs=bcs,
            J=self.jacobian, petsc_options_prefix="afm_private_plastic_shell_",
            petsc_options=options)
        def refresh(x):
            x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
            fp.assign(x, state)
            self.refresh(time=time, dt=dt)
        def residual(snes, x, b):
            refresh(x)
            fp.assemble_residual(snes, x, b, state, problem.F, problem.J, bcs)
        def jacobian(snes, x, A, P):
            refresh(x)
            fp.assemble_jacobian(snes, x, A, P, state, problem.J, None, bcs)
        problem.solver.setFunction(residual, problem.b)
        problem.solver.setJacobian(jacobian, problem.A, problem.P_mat)
        try:
            problem.solve()
            reason = problem.solver.getConvergedReason()
            if reason <= 0:
                raise RuntimeError(f"Plastic shell increment rejected (SNES reason {reason}, "
                    f"time={time:g}, iterations={problem.solver.getIterationNumber()}, "
                    f"residual={problem.solver.getFunctionNorm():.6g}).")
            self.refresh(time=time, dt=dt)
            self.section.commit()
            self.accepted_time = float(time)
        except Exception:
            state.x.array[:] = old
            state.x.scatter_forward()
            self.section.restore(accepted_layers)
            raise
        finally:
            # Avoid retaining the Python callbacks and their PETSc problem.
            problem.solver.setFunction(None)
            problem.solver.setJacobian(None)

    def save(self, path, *, path_identity):
        if self.reference_maps is not None:
            raise ValueError("Curved chart restart requires a verified reference geometry identity.")
        from .. import checkpointing as cp
        path = Path(path)
        comm = self.section.domain.comm
        bundle = cp.save_portable_state_bundle(path, state={"shell": self.state})
        layer_path = path.with_name(f"{path.stem}.{bundle['generation']}.section.npz")
        self.section.save(layer_path)
        error = None
        if comm.rank == 0:
            try:
                record = dict(schema="private-flat-plastic-shell.v1", path_identity=path_identity,
                              time=self.accepted_time, bundle=bundle, section=cp.checkpoint_file_record(layer_path))
                cp.atomic_write_text(path, json.dumps(record, allow_nan=False))
            except Exception as exc:
                error = str(exc)
        error = comm.bcast(error, root=0)
        if error is not None:
            raise RuntimeError(error)

    def load(self, path, *, path_identity):
        if self.reference_maps is not None:
            raise ValueError("Curved chart restart requires a verified reference geometry identity.")
        from .. import checkpointing as cp
        path = Path(path)
        comm = self.section.domain.comm
        record, error = None, None
        if comm.rank == 0:
            try:
                record = json.loads(path.read_text())
                if (record["schema"] != "private-flat-plastic-shell.v1"
                        or record["path_identity"] != path_identity or not np.isfinite(record["time"])):
                    raise ValueError("Incompatible shell checkpoint identity or time.")
                cp.validate_checkpoint_record(path.parent, record["section"])
            except Exception as exc:
                error = str(exc)
        record, error = comm.bcast((record, error), root=0)
        if error is not None:
            raise ValueError(error)
        old = self.state.x.array.copy()
        history = self.section.snapshot()
        try:
            cp.load_portable_state_bundle(path, state={"shell": self.state},
                record=record["bundle"]["record"], identities=record["bundle"]["identities"])
            self.section.load(path.parent/record["section"]["path"])
            self.accepted_time = float(record["time"])
        except Exception:
            self.state.x.array[:] = old
            self.state.x.scatter_forward()
            self.section.restore(history)
            raise


# Compatibility for the original private verification route.
FlatPlasticShellAssembly = PlasticShellAssembly
