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


def _load_terms(expression, space):
    # Linearity permits independent loads without baking their combination
    # into a new binary. Keep each integral's own mesh tags and constants.
    terms = tuple(bind(ufl.Form([i]), space) for i in expression.integrals())
    if not terms:
        raise UnsupportedForm("Expected a load integral.")
    return terms


def _assemble(terms):
    vector = fem.assemble_vector(terms[0][0]).array.copy()
    for form, _ in terms[1:]:
        vector += fem.assemble_vector(form).array
    return vector


def assembled_load(expression, space):
    return _assemble(_load_terms(expression, space))


def actions(system, solution):
    """Return the unmodified internal and applied nodal forces, including supports."""
    space = solution.function_space
    form, _ = bind(system.lhs_form(), space)
    matrix = fem.assemble_matrix(form)
    return matrix.to_scipy() @ solution.x.array, assembled_load(system.rhs_form(), space)


@dataclass(frozen=True)
class _DirectInfo:
    residual_norm: float
    relative_residual: float
    constrained_residual_sum: float | None
    converged: bool = True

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
        V = solution.function_space
        if V.mesh.comm.size != 1 or solution.x.array.dtype != np.float64:
            raise UnsupportedForm("Requires one rank and real float64.")
        if any(not V._cpp_object.contains(bc.function_space) for bc in bcs):
            raise ValueError("AFM-SERIAL-LINEAR: constraint belongs to another space.")
        self.solution, self.bcs = solution, tuple(bcs)
        a, self.lhs_key = bind(lhs, V)
        self.rhs = _load_terms(rhs, V)
        self.signatures = [self.lhs_key, *(key for _, key in self.rhs)]
        self.constants = [(c, c.value.copy()) for c in lhs.constants()]
        self.matrix = fem.assemble_matrix(a).to_scipy().tocsr(copy=True)
        self.fixed = np.zeros(self.matrix.shape[0], dtype=bool)
        for bc in self.bcs:
            self.fixed[bc.dof_indices()[0]] = True
        free = ~self.fixed
        if not (projection or self.fixed.any()) or not free.any():
            raise SingularSystem("Check the constrained and free degrees of freedom.")
        try:
            self.factor = splu(self.matrix[free][:, free].tocsc())
        except RuntimeError as exc:
            raise SingularSystem("Factorization failed; check supports.") from exc
        pivots = np.abs(self.factor.U.diagonal())
        if pivots.min() <= np.finfo(float).eps * pivots.size * pivots.max():
            raise SingularSystem("Near singular matrix; check supports.")
        self.solve_count = 0
        self.closed = False
        self.last_solve_info = None

    def solve(self):
        if self.closed:
            raise RuntimeError("Prepared solve is closed.")
        self.last_solve_info = None
        if any(not np.array_equal(c.value, old) for c, old in self.constants):
            raise ValueError("AFM-SERIAL-LINEAR: matrix constants changed; prepare again.")
        b = _assemble(self.rhs)
        x = np.zeros_like(b)
        seen = np.zeros_like(self.fixed)
        for bc in self.bcs:
            indices = bc.dof_indices()[0]
            common = indices[seen[indices]]
            old = x[common]
            bc.set(x)
            if not np.array_equal(old, x[common]):
                raise ValueError("AFM-SERIAL-LINEAR: conflicting Dirichlet values.")
            seen[indices] = True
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
                "solver": {"kind": "scipy.sparse.linalg.splu", "forms": "precompiled",
                           "signatures": self.signatures, "precision": "float64"}}

    def close(self):
        self.factor = self.matrix = self.rhs = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
