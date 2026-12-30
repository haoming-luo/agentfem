# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Linear continuum shell patch, rank, thickness and orientation controls."""

import basix
import numpy as np
import pytest
from mpi4py import MPI
from agentfem import constitutive, fields, mesh, operators


def panel(axis=2, h=0.1, *, taper=0.0, skew=0.0):
    i, j = (axis + 1) % 3, (axis + 2) % 3
    x, y, z = basix.cell.geometry(basix.CellType.hexahedron).T[[i, j, axis]] - 0.5
    xyz = np.column_stack((2 * x * (1 + taper * z) + y * skew, y, z * h))
    grid = mesh.from_arrays(
        cells=np.arange(8).reshape(1, -1),
        coordinates=xyz,
        cell_type="hexahedron",
        comm=MPI.COMM_SELF,
    )
    return fields.displacement(grid)


def stiffness(u, axis=2, E=100):
    law = constitutive.isotropic_elastic(young=float(E), poisson=0.25, density=1.0)
    return operators.solid_shell_stiffness(u, law, thickness_axis=axis)


def dense(op):
    a = op.assemble_matrix()
    if hasattr(a, "toarray"):
        return a.toarray()
    try:
        return a.getValues(range(24), range(24))
    finally:
        a.destroy()


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("taper", [0.0, 0.08])
def test_six_rigid_modes_and_affine_energy(axis, taper):
    u = panel(axis, taper=taper)
    A = dense(stiffness(u, axis))
    assert np.allclose(A, A.T)
    lam = np.linalg.eigvalsh(A)
    assert np.max(abs(lam[:6])) < 1.0e-10 * lam[-1] and lam[6] > 1.0e-8 * lam[-1]
    u.value.interpolate(
        lambda p: np.vstack((1.0 - p[1] - p[2], p[0] + p[2], p[0] - p[1]))
    )
    assert np.linalg.norm(A @ u.value.x.array) < 1.0e-9
    for k, modulus in enumerate((100 / (1 - 0.25**2), 100 / (1 - 0.25**2), 100)):
        u.value.interpolate(lambda p, axis=k: np.eye(3)[axis, :, None] * p[axis])
        assert u.value.x.array @ A @ u.value.x.array == pytest.approx(0.2 * modulus)


def test_bending_is_cubic_in_thickness_and_linear_in_modulus():
    # Nodal u_x=-xz, w=x²/2 (constant at the two ends). At the centre line
    # the only strain is -z. No parasitic shear energy is admissible.
    for h, E in [(0.05, 100.0), (0.1, 100.0), (0.05, 300.0)]:
        u = panel(h=h)
        u.value.interpolate(
            lambda p: np.vstack((-p[0] * p[2], p[0] * 0, p[0] ** 2 / 2))
        )
        A = dense(stiffness(u, E=E))
        assert u.value.x.array @ A @ u.value.x.array == pytest.approx(
            E / (1 - 0.25**2) * 2 * h**3 / 12
        )


def test_unsupported_layers():
    with pytest.raises((ValueError, RuntimeError), match="rectangular"):
        stiffness(panel(skew=0.2))
    with pytest.raises(ValueError, match="axis"):
        stiffness(panel(), axis=3)
    with pytest.raises(ValueError, match="Hex8"):
        stiffness(
            fields.displacement(
                mesh.rectangle((0.0, 0.0), (1.0, 1.0), (1, 1), comm=MPI.COMM_SELF)
            )
        )
