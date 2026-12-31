# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""One-rank real linear systems with installed forms and sparse direct factors."""

from dataclasses import asdict, dataclass

from dolfinx import fem
import numpy as np
import ufl

from ._compiled_forms import ElementMismatch, UnsupportedForm, bind, compile_integral

from ._serial_factor import (EquilibratedLU, SingularSystem, algebra, close_factor,
                             direct_options, factorize, residual_norm)
from . import _cudss


def _factor(matrix, free, package=None, *, equilibrate=False):
    reduced = matrix[free][:, free]
    if equilibrate and package is None:
        return EquilibratedLU(reduced)
    return factorize(reduced, package)


def _set_constraints(bcs, x):
    seen = np.zeros(x.size, dtype=bool)
    for bc in bcs:
        indices = bc.dof_indices()[0]
        common = indices[seen[indices]]
        old = x[common]
        bc.set(x)
        if not np.array_equal(old, x[common]):
            raise ValueError("AFM-SERIAL-LINEAR: conflicting Dirichlet values.")
        seen[indices] = True
    return seen


@dataclass(frozen=True)
class _ChangeOfBasis:
    form: object
    transform: object


def _bind_term(term, space):
    try:
        return bind(term, space)
    except ElementMismatch as exc:
        # The custom nodal S2 hash can vary across BLAS implementations.
        # Never edit UFCx metadata or accept an incompatible compiled form.
        from ..elements._quad8 import hex20_displacement_element, hex20_moments
        args = term.arguments()
        if (len(args) != 2 or term.coefficients()
                or space.mesh.topology.cell_name() != "hexahedron"
                or space.ufl_element() != hex20_displacement_element()):
            raise
        W = fem.functionspace(space.mesh, hex20_moments())
        native = ufl.replace(term, {a: ufl.Argument(W, a.number()) for a in args})
        compiled, key = bind(native, W)
        # Map nodal values to edge averages (Simpson's rule on a quadratic).
        # This is a square change of basis before loads or BC elimination.
        transform = fem.interpolation_matrix(space, W).to_scipy().tocsr(copy=True)
        transform.eliminate_zeros()
        import logging
        logging.getLogger(__name__).info("%s Using equivalent S2 edge moments.", exc)
        return _ChangeOfBasis(compiled, transform), key


def _terms(expression, space, *, jit=False):
    if jit:
        return ((compile_integral(expression, space), None),)
    # Compose installed kernels, not whole problems. A new sum (C/dt + K,
    # convection, multiple loads) needs no extra compiled binary.
    terms = tuple(_bind_term(ufl.Form([i]), space) for i in expression.integrals())
    if not terms:
        raise UnsupportedForm("Expected at least one integral.")
    return terms


def _assemble(terms):
    vector = fem.assemble_vector(terms[0][0]).array.copy()
    for form, _ in terms[1:]:
        vector += fem.assemble_vector(form).array
    return vector


def _space(expression, rank):
    if not isinstance(expression, ufl.Form) or len(expression.arguments()) != rank:
        raise UnsupportedForm(f"Expected a rank-{rank} UFL form.")
    return expression.arguments()[0].ufl_function_space()


def assembled_load(expression, space=None):
    return _assemble(_terms(expression, _space(expression, 1) if space is None else space))


def _matrix(terms, *, keep_blocks=False):
    matrix = None
    for form, _ in terms:
        change = isinstance(form, _ChangeOfBasis)
        native = fem.assemble_matrix(form.form if change else form)
        # A single assembled term can lend its block structure to a Newton
        # correction. Multi-term sums still use the original scalar order.
        if keep_blocks and len(terms) == 1 and not change:
            return native.to_scipy()
        term = native.to_scipy().tocsr(copy=True)
        if change:
            P = form.transform
            term = (P.T @ term @ P).tocsr()
        matrix = term if matrix is None else matrix + term
    return matrix


def assembled_matrix(expression, space=None):
    return _matrix(_terms(expression, _space(expression, 2) if space is None else space))


def actions(system, solution):
    """Return the unmodified internal and applied nodal forces, including supports."""
    space = solution.function_space
    matrix = assembled_matrix(system.lhs_form(), space)
    return matrix @ solution.x.array, assembled_load(system.rhs_form(), space)


@dataclass(frozen=True)
class _DirectInfo:
    residual_norm: float
    relative_residual: float
    constrained_residual_sum: float | None
    converged: bool = True
    iterations: int = 1
    kind: str = "scipy_sparse_direct"

    def as_dict(self):
        return asdict(self)


def _direct_package(options, *, periodic=False):
    """Select only an explicitly supported serial policy before form assembly."""
    allowed = (None, *direct_options())
    if periodic:
        from ..solvers import LinearSolverOptions
        allowed += (LinearSolverOptions(mpc_assembly="algebraic"),)
    package = getattr(options, "factor_solver_type", None)
    if options not in allowed:
        if package == _cudss.PACKAGE:
            raise UnsupportedForm("nvidia_cudss supports direct_solver only, without PETSc overrides.")
        if package:
            raise UnsupportedForm(f"Explicit solver package {package!r} requires PETSc.")
        raise UnsupportedForm("Specialized solver options require PETSc.")
    algebra(package)
    return package


def _jit_forms(package):
    from dolfinx import has_petsc
    return has_petsc and package == _cudss.PACKAGE


class PreparedSerialLinear:
    """Retain one factorization; reject changes to the prepared operator."""

    @classmethod
    def from_system(cls, system, solution, bcs, options, mpc, *, plan=None):
        graph = None
        if mpc is not None:
            from ._serial_periodic import SerialPeriodic
            graph = getattr(mpc, "backend", None)
            if not isinstance(graph, SerialPeriodic):
                raise UnsupportedForm("Other MPC types require PETSc.")
            if graph.function_space != solution.function_space:
                raise ValueError("MPC belongs to another space.")
        package = _direct_package(options, periodic=graph is not None)
        return cls(system.lhs_form(), system.rhs_form(), solution, bcs,
                   graph=graph, package=package, plan=plan,
                   equilibrate=getattr(system, "_mixed_units", False))

    def __init__(self, lhs, rhs, solution, bcs=(), *, projection=False, graph=None,
                 package=None, plan=None, equilibrate=False):
        self._set_space(solution, bcs)
        V = solution.function_space
        jit = _jit_forms(package)
        a = _terms(lhs, V, jit=jit)
        self.rhs = _terms(rhs, V, jit=jit)
        self.signatures = [key for _, key in a + self.rhs if key is not None]
        self._remember_operator((lhs,))
        self._factorize(_matrix(a, keep_blocks=plan is not None),
                        require_support=solution.ufl_shape and not projection,
                        graph=graph, package=package, plan=plan, equilibrate=equilibrate)

    def _set_space(self, solution, bcs):
        V = solution.function_space
        if V.mesh.comm.size != 1 or solution.x.array.dtype != np.float64:
            raise UnsupportedForm("Requires one rank and real float64.")
        if any(not V._cpp_object.contains(bc.function_space) for bc in bcs):
            raise ValueError("AFM-SERIAL-LINEAR: constraint belongs to another space.")
        self.solution, self.bcs = solution, tuple(bcs)

    def _remember_operator(self, forms):
        # A coefficient may occur in mass, stiffness and damping. Keep one
        # snapshot per field. Live loads and prescribed values are RHS data.
        constants, fields = {}, {}
        for form in forms:
            constants.update((id(c), c) for c in form.constants())
            fields.update((id(c), c) for c in form.coefficients())
        self.constants = [(c, c.value.copy()) for c in constants.values()]
        coords = self.solution.function_space.mesh.geometry.x
        self._matrix_inputs = [(c.x.array, c.x.array.copy(), "coefficient field") for c in fields.values()]
        self._matrix_inputs.append((coords, coords.copy(), "mesh coordinates"))

    def _factorize(self, matrix, *, require_support, graph=None, package=None, plan=None,
                   equilibrate=False):
        self.algebra = algebra(package)
        self.matrix = matrix
        self.fixed = np.zeros(self.matrix.shape[0], dtype=bool)
        for bc in self.bcs:
            self.fixed[bc.dof_indices()[0]] = True
        free = ~self.fixed
        # Positive capacity or convection can anchor a scalar problem by itself.
        if (require_support and not self.fixed.any()) or not free.any():
            raise SingularSystem("Check the constrained and free degrees of freedom.")
        self.graph = graph
        self.transform = None
        self._owns_factor = plan is None
        if plan is not None:
            if package != _cudss.PACKAGE or graph is not None:
                raise UnsupportedForm("A retained cuDSS plan requires direct Dirichlet reduction.")
            plan.refactor(self.matrix, free=free, reuse_numeric=True)
            self.factor = plan
        elif graph is None:
            self.factor = _factor(self.matrix, free, package, equilibrate=equilibrate)
        else:
            self.transform = T = graph.reduction(self.fixed)
            if not T.shape[1]:
                raise SingularSystem("No independent degrees of freedom remain.")
            self.factor = _factor(T.T @ self.matrix @ T, slice(None), package, equilibrate=equilibrate)
        self.solve_count = 0
        self.closed = False
        self.last_solve_info = None

    def _load_vector(self):
        return _assemble(self.rhs)

    def solve(self):
        if self.closed:
            raise RuntimeError("Prepared solve is closed.")
        self.last_solve_info = None
        if any(not np.array_equal(c.value, old) for c, old in self.constants):
            raise ValueError("AFM-SERIAL-LINEAR: matrix constants changed; prepare again.")
        for current, old, label in self._matrix_inputs:
            if not np.array_equal(current, old):
                raise ValueError(f"AFM-SERIAL-LINEAR: {label} changed; prepare again.")
        b = self._load_vector()
        x = np.zeros_like(b)
        if not np.array_equal(_set_constraints(self.bcs, x), self.fixed):
            raise ValueError("AFM-SERIAL-LINEAR: constrained DOFs changed; prepare again.")
        free = ~self.fixed
        T = self.transform
        if T is not None:
            x[self.graph.slaves] = x[self.graph.roots]
        rhs = b - self.matrix @ x
        if T is None:
            lifted = rhs[free]
            x[free] = self.factor.solve(lifted)
        else:
            lifted = T.T @ rhs
            reduced = self.factor.solve(lifted)
            correction = T @ reduced
            x += correction
        residual = self.matrix @ x - b
        # Project before subtracting. Opposite face loads can cancel down
        # to roundoff; test the reduced equation against its own RHS.
        defect = residual[free] if T is None else T.T @ (self.matrix @ correction) - lifted
        if isinstance(self.factor, EquilibratedLU) and T is None and x[self.fixed].any():
            # Check the actual reduced equation. Including the prescribed
            # terms a second time can swamp a small lifted load.
            trial = x.copy()
            trial[self.fixed] = 0.
            defect = (self.matrix @ trial)[free] - lifted
        norm = residual_norm(defect)
        scale = max(residual_norm(lifted), np.finfo(float).tiny)
        relative = norm / scale if np.isfinite(scale) else np.inf
        if isinstance(self.factor, EquilibratedLU):
            # A small force error alone can hide an unsatisfied pressure row.
            d = self.factor.scale
            weighted = residual_norm(d * lifted)
            balanced = residual_norm(d * defect) / max(weighted, np.finfo(float).tiny)
            if not np.isfinite(weighted) or not balanced <= 1.e-9:
                raise RuntimeError("AFM-SERIAL-RESIDUAL: mixed solution failed the scaled residual check.")
            if relative > 1.e-9 and np.isfinite(relative):
                from .._linear_roundoff import row_roundoff
                A = (self.matrix[free][:, free] if T is None else T.T @ self.matrix @ T).tocsr()
                action = abs(A) @ abs(x[free] if T is None else reduced)
                relative = row_roundoff(defect, lifted, action, np.diff(A.indptr))
            relative = max(relative, balanced)
        if not np.isfinite(x).all() or not np.isfinite(residual).all() or not relative <= 1e-9:
            raise RuntimeError("AFM-SERIAL-RESIDUAL: sparse solution failed the free residual check.")
        self.solution.x.array[:] = x
        self.solve_count += 1
        # A scalar flux can be summed. Cartesian reaction components cannot.
        scalar = not self.solution.ufl_shape
        self.last_solve_info = _DirectInfo(
            norm, relative, float(residual[self.fixed].sum()) if scalar else None,
            kind={"mumps.Context": "mumps_direct", _cudss.ALGEBRA: "nvidia_cudss_direct"}.get(
                self.algebra, "scipy_sparse_direct"),
        )
        return self.solution

    def summary(self):
        evidence = {}
        if isinstance(self.factor, EquilibratedLU):
            evidence["equilibration"] = "symmetric_diagonal"
        if self.graph is not None and self.last_solve_info is not None:
            x = self.solution.x.array
            diff = x[self.graph.slaves] - x[self.graph.roots]
            evidence = {"periodic_relative_error": float(np.linalg.norm(diff) / max(np.linalg.norm(x), 1.e-30)),
                        "relative_residual": self.last_solve_info.relative_residual}
        return {**evidence, "kind": "prepared_serial_linear", "closed": self.closed,
                "matrix_assembly_count": 1, "rhs_assembly_count": self.solve_count,
                "solve_count": self.solve_count,
                "solver": {"kind": self.algebra, "forms": "precompiled" if self.signatures else "jit",
                           "signatures": self.signatures, "precision": "float64"}}

    def close(self):
        if self._owns_factor:
            close_factor(self.factor)
        self.factor = self.matrix = self.transform = self.rhs = None
        self._matrix_inputs = self.constants = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
