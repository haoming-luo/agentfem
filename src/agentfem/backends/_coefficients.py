# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Material data are live coefficients, never baked into installed kernels."""


def live_scalars(field, *values):
    from dolfinx import has_petsc
    if not has_petsc:
        from dolfinx import fem
        import numpy as np
        import ufl
        domain = ufl.domain.extract_unique_domain(field)
        if domain is not None and domain.ufl_cargo() is not None:
            data = fem.Constant(domain, np.asarray(values, dtype=np.float64))
            return tuple(data[i] for i in range(len(values)))
    return values
