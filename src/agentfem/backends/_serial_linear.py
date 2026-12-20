# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""One-rank real linear systems with installed forms and SciPy sparse LU."""

from dataclasses import asdict, dataclass

from dolfinx import fem
import numpy as np
from scipy.sparse.linalg import splu
import ufl

from ._compiled_forms import UnsupportedForm, bind


class SingularSystem(ValueError):
    """An installed form is available but its restraints do not define a solution."""

    agentfem_code = "AFM-SERIAL-SINGULAR"


def _factor(matrix, free):
    try:
        factor = splu(matrix[free][:, free].tocsc())
    except RuntimeError as exc:
        raise SingularSystem("Factorization failed; check supports.") from exc
    pivots = np.abs(factor.U.diagonal())
    if (not np.isfinite(pivots).all()
            or pivots.min() <= np.finfo(float).eps * pivots.size * pivots.max()):
        raise SingularSystem("Near singular matrix; check supports.")
    return factor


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


def _terms(expression, space):
    # Compose installed kernels, not whole problems. A new sum (C/dt + K,
    # convection, multiple loads) needs no extra compiled binary.
    terms = tuple(bind(ufl.Form([i]), space) for i in expression.integrals())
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


def _matrix(terms):
    matrix = None
    for form, _ in terms:
        native = fem.assemble_matrix(form)
        term = native.to_scipy().tocsr(copy=True)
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

    def as_dict(self):
        return {"kind": "scipy_sparse_direct", **asdict(self)}


class PreparedSerialLinear:
    """Retain one factorization; reject changes to the prepared operator."""

    @classmethod
    def from_system(cls, system, solution, bcs, options, mpc):
        if options is not None or mpc is not None:
            raise UnsupportedForm("Explicit solver options and MPC require PETSc.")
        return cls(system.lhs_form(), system.rhs_form(), solution, bcs)

    def __init__(self, lhs, rhs, solution, bcs=(), *, projection=False):
        self._set_space(solution, bcs)
        V = solution.function_space
        a = _terms(lhs, V)
        self.rhs = _terms(rhs, V)
        self.signatures = [key for _, key in a + self.rhs]
        self.constants = [(c, c.value.copy()) for c in lhs.constants()]
        self._factorize(_matrix(a), require_support=solution.ufl_shape and not projection)

    def _set_space(self, solution, bcs):
        V = solution.function_space
        if V.mesh.comm.size != 1 or solution.x.array.dtype != np.float64:
            raise UnsupportedForm("Requires one rank and real float64.")
        if any(not V._cpp_object.contains(bc.function_space) for bc in bcs):
            raise ValueError("AFM-SERIAL-LINEAR: constraint belongs to another space.")
        self.solution, self.bcs = solution, tuple(bcs)

    def _factorize(self, matrix, *, require_support):
        self.matrix = matrix
        self.fixed = np.zeros(self.matrix.shape[0], dtype=bool)
        for bc in self.bcs:
            self.fixed[bc.dof_indices()[0]] = True
        free = ~self.fixed
        # Positive capacity or convection can anchor a scalar problem by itself.
        if (require_support and not self.fixed.any()) or not free.any():
            raise SingularSystem("Check the constrained and free degrees of freedom.")
        self.factor = _factor(self.matrix, free)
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
        b = self._load_vector()
        x = np.zeros_like(b)
        _set_constraints(self.bcs, x)
        free = ~self.fixed
        lifted = (b - self.matrix @ x)[free]
        x[free] = self.factor.solve(lifted)
        residual = self.matrix @ x - b
        norm = float(np.linalg.norm(residual[free]))
        relative = norm / max(float(np.linalg.norm(lifted)), np.finfo(float).tiny)
        if not np.isfinite(x).all() or not np.isfinite(residual).all() or not relative <= 1e-9:
            raise RuntimeError("AFM-SERIAL-RESIDUAL: sparse solution failed the free residual check.")
        self.solution.x.array[:] = x
        self.solve_count += 1
        # A scalar flux can be summed. Cartesian reaction components cannot.
        scalar = not self.solution.ufl_shape
        self.last_solve_info = _DirectInfo(
            norm, relative, float(residual[self.fixed].sum()) if scalar else None
        )
        return self.solution

    def summary(self):
        return {"kind": "prepared_serial_linear", "closed": self.closed,
                "matrix_assembly_count": 1, "rhs_assembly_count": self.solve_count,
                "solve_count": self.solve_count,
                "solver": {"kind": "scipy.sparse.linalg.splu", "forms": "precompiled",
                           "signatures": self.signatures, "precision": "float64"}}

    def close(self):
        self.factor = self.matrix = self.rhs = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
