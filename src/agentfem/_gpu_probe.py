# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit, independent FP64 probes. No model setup, downloads or default changes."""

import numpy as np

from .dependencies import CudaUnavailable


def _sparse():
    from scipy.sparse import csr_array
    from .backends._cudss import PACKAGE
    from .backends._local_lu import solve_columns

    # A nonsymmetric block solve also checks column-major transfer.
    matrix = csr_array([[2., 2.], [3., 5.]])
    answer = solve_columns(matrix, np.eye(2), PACKAGE)
    np.testing.assert_allclose(answer, [[1.25, -.5], [-.75, .5]], atol=1.e-13, rtol=1.e-12)


def _j2():
    from .constitutive import _j2_batch, J2TabulatedIsotropicHardening, TabulatedIsotropicHardening

    curve = TabulatedIsotropicHardening((0., .001, .003), (200., 230., 245.))
    law = J2TabulatedIsotropicHardening(2.e5, .3, curve)
    strains = np.zeros((2, 3, 3))
    strains[1, 0, 1] = strains[1, 1, 0] = .004
    values = _j2_batch.integrate(law, strains, np.zeros_like(strains), np.zeros(2), device="cuda")
    for i, strain in enumerate(strains):
        ref = law.update(strain)
        expected = (ref.stress, ref.algorithmic_tangent, ref.state.plastic_strain,
                    ref.state.equivalent_plastic_strain, ref.plastic_multiplier_increment)
        for field, target in zip(values, expected, strict=True):
            np.testing.assert_allclose(field[i], target, rtol=1.e-10,
                                       atol=1.e-9 if field.ndim == 5 else 1.e-12)


def _explicit():
    """A single affine, prescribed Tet4 tests transfer, response and nodal reduction."""
    from .mechanics._resident_solid import ResidentSolid
    from .materials.properties import ElasticIsotropicProperties

    xyz = np.vstack((np.zeros(3), np.eye(3)))
    solid = ResidentSolid(xyz, [[0, 1, 2, 3]], np.zeros_like(xyz), density=1.,
                          law=ElasticIsotropicProperties(name="probe", young=100., poisson=0., density=1.),
                          constrained=np.arange(12), device="cuda")
    motion = np.zeros((1, 12, 3))
    motion[0, 3, 0] = .01
    result = solid.advance(.001, 1, motion=motion)
    np.testing.assert_allclose(result["stress"][0], np.diag([1., 0., 0.]), atol=1.e-12)
    np.testing.assert_allclose(result["residual"][:, 0], [-1/6, 1/6, 0., 0.], atol=1.e-12)


def _finite():
    """Two banks and a cache hit, using a failed fiber with a live matrix."""
    from .constitutive import fiber_damage, neo_hookean
    from .mechanics._resident_solid import ResidentSolid

    xyz = np.vstack((np.zeros(3), np.eye(3)))
    matrix = neo_hookean(young=75., poisson=.25, density=2.)
    law = fiber_damage(matrix=matrix, directions=((1., 0., 0.),), stiffness=(100.,),
                       onset_energy=(.005,), failure_energy=(.05,))
    solid = ResidentSolid(xyz, [[0, 1, 2, 3]], np.zeros_like(xyz), density=2.,
                          law=law, constrained=np.arange(12), device="cuda")
    table = np.zeros((4, 12, 3))
    for strain in (.04, .12, .08):
        table[:, 3, 0] = strain
        result = solid.advance(.0001, 4, motion=table, capture=True)
    if solid.storage.stats["graph_hits"] != 1:
        raise RuntimeError("Expected one CUDA graph replay during the finite-strain probe.")
    np.testing.assert_allclose(result["dissipated_energy"], .05, atol=1.e-12)
    p = 30 * (1.08 - 1/1.08 + np.log(1.08)/1.08)
    np.testing.assert_allclose(result["first_piola"][0, 0, 0], p, atol=1.e-12)


def _check(probe):
    try:
        from mpi4py import MPI
        if MPI.COMM_WORLD.size != 1:
            return {"status": "unavailable", "reason": "CUDA probes require one rank."}
        probe()
    except Exception as exc:
        # A broken optional library must not suppress the other probe or
        # change the readiness of the default finite-element runtime.
        unavailable = isinstance(exc, (ImportError, OSError, CudaUnavailable))
        return {"status": "unavailable" if unavailable else "failed",
                "reason": f"{type(exc).__name__}: {exc}"[:500]}
    return {"status": "passed"}


def probe(*names):
    checks = {"nvidia_cudss": _sparse, "j2_cuda": _j2,
              "resident_explicit_cuda": _explicit, "resident_finite_graph": _finite}
    return {name: _check(checks[name]) for name in names or checks}
