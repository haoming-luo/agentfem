# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""One-rank real linear systems with installed forms and SciPy sparse LU."""

from dataclasses import asdict, dataclass

from dolfinx import fem
import numpy as np
from scipy.sparse.linalg import splu

from ._compiled_forms import bind


@dataclass(frozen=True)
class _DirectInfo:
    residual_norm: float
    relative_residual: float
    constrained_residual_sum: float
    converged: bool = True

    def as_dict(self):
        return {"kind": "scipy_sparse_direct", **asdict(self)}


class PreparedSerialLinear:
    """Retain one factorization; reject changes to the prepared operator."""

    def __init__(self, system, solution, bcs, options, mpc):
        V = solution.function_space
        if V.mesh.comm.size != 1 or solution.x.array.dtype != np.float64:
            raise ValueError("AFM-SERIAL-LINEAR: requires one rank and real float64.")
        if options is not None or mpc is not None:
            raise ValueError("AFM-SERIAL-LINEAR: explicit solver options and MPC require PETSc.")
        if not bcs or any(bc.function_space != V._cpp_object for bc in bcs):
            raise ValueError("AFM-SERIAL-LINEAR: expected full-space Dirichlet conditions.")
        self.solution, self.bcs = solution, tuple(bcs)
        lhs = system.lhs_form()
        a, self.lhs_key = bind(lhs, V)
        self.rhs, self.rhs_key = bind(system.rhs_form(), V)
        self.constants = [(c, c.value.copy()) for c in lhs.constants()]
        self.matrix = fem.assemble_matrix(a).to_scipy().tocsr(copy=True)
        self.fixed = np.zeros(self.matrix.shape[0], dtype=bool)
        for bc in self.bcs:
            self.fixed[bc.dof_indices()[0]] = True
        free = ~self.fixed
        if not self.fixed.any() or not free.any():
            raise ValueError("AFM-SERIAL-LINEAR: check constrained and free DOFs.")
        self.factor = splu(self.matrix[free][:, free].tocsc())
        self.closed = False
        self.last_solve_info = None

    def solve(self):
        if self.closed:
            raise RuntimeError("Prepared solve is closed.")
        self.last_solve_info = None
        if any(not np.array_equal(c.value, old) for c, old in self.constants):
            raise ValueError("AFM-SERIAL-LINEAR: matrix constants changed; prepare again.")
        b = fem.assemble_vector(self.rhs).array.copy()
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
        self.last_solve_info = _DirectInfo(norm, relative, float(residual[self.fixed].sum()))
        return self.solution

    def summary(self):
        return {"kind": "prepared_serial_linear", "closed": self.closed,
                "solver": {"kind": "scipy.sparse.linalg.splu", "forms": "precompiled",
                           "signatures": [self.lhs_key, self.rhs_key], "precision": "float64"}}

    def close(self):
        self.factor = self.matrix = self.rhs = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
